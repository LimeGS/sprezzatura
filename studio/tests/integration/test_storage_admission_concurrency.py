"""Regression tests for short-lock storage reservations and unlocked file copies."""

from __future__ import annotations

import errno
import hashlib
import threading
import time
from collections import namedtuple
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import select
from studio_api.db import SessionLocal, ensure_utc
from studio_api.errors import ApiError
from studio_api.models import Resource, ResourceLocation, ResourceRevision, StorageReservation, UploadSession
from studio_api.schemas import RunCreate
from studio_api.services import engine as engine_service
from studio_api.services import resources as resources_service
from studio_api.services import runs as runs_service
from studio_api.settings import settings
from studio_scheduler.main import expire_reservations, process_imports
from test_preparation_storage import bounded_request
from test_resources_flow import npy_bytes, upload_bytes


def _fake_disk(free_bytes: int):
    return lambda _: namedtuple("Disk", "total used free")(max(free_bytes, 1 << 30), 0, free_bytes)


def _create_managed_revision(project_id: str, name: str, data: bytes) -> tuple[str, Path]:
    dest_dir = (
        resources_service.managed_data_root(project_id) / f"rev-{hashlib.sha256(name.encode()).hexdigest()[:12]}" / "r1"
    )
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / name
    path.write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    with SessionLocal() as session:
        res = Resource(project_id=project_id, name=name, kind="file", status="AVAILABLE", created_by="dev")
        session.add(res)
        session.flush()
        rev = ResourceRevision(
            resource_id=res.id,
            revision_no=1,
            content_sha256=sha,
            bytes=len(data),
            scientific_meta={"verification_scope": "FULL_FILE_SHA256"},
            created_by="dev",
        )
        session.add(rev)
        session.flush()
        loc = ResourceLocation(
            revision_id=rev.id,
            scheme="managed",
            path=str(path.resolve()),
            size=len(data),
            verified_sha256=sha,
            is_managed=True,
            read_only=True,
        )
        session.add(loc)
        session.commit()
        return rev.id, path


def test_stage_inputs_allows_concurrent_create_run_and_expire_reservations(
    client, headers, project_id, request_body, monkeypatch, tmp_path
):
    data = b"A" * (2 << 20)
    rev_id, _ = _create_managed_revision(project_id, "volume.bin", data)

    entered = threading.Event()
    release = threading.Event()
    original_stage_stream = engine_service._stage_stream

    def blocked_stage_stream(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=5.0), "concurrent operations deadlocked waiting on staging copy"
        return original_stage_stream(*args, **kwargs)

    monkeypatch.setattr(engine_service, "_stage_stream", blocked_stage_stream)

    work = tmp_path / "stage-concurrent" / "work"
    work.mkdir(parents=True, mode=0o700)
    stage_error: list[BaseException | None] = [None]

    def run_stage():
        try:
            with SessionLocal() as session:
                engine_service.stage_inputs(session, project_id, work, {"volume.bin": rev_id})
        except BaseException as exc:  # pragma: no cover - surfaced by assertion
            stage_error[0] = exc

    worker = threading.Thread(target=run_stage)
    worker.start()
    try:
        assert entered.wait(timeout=5.0)
        # While blocked mid-copy, the temporary staging reservation must be HELD.
        with SessionLocal() as db:
            held = list(db.scalars(select(StorageReservation).where(StorageReservation.state == "HELD")))
            assert len(held) == 1
            assert held[0].run_id is None
            assert held[0].bytes >= len(data)
            assert held[0].expires_at is not None

        # Concurrent expire_reservations succeeds immediately without blocking.
        t0 = time.perf_counter()
        assert expire_reservations() == 0
        assert (time.perf_counter() - t0) < 1.0

        # Concurrent create_run succeeds immediately without blocking on the copy.
        body = bounded_request(request_body)
        with SessionLocal() as db:
            t1 = time.perf_counter()
            run, _ = runs_service.create_run(
                db,
                project_id=project_id,
                actor="dev",
                payload=RunCreate(name="concurrent-during-stage", **body),
                config=settings(),
                correlation_id="test",
            )
            db.commit()
            assert (time.perf_counter() - t1) < 1.0
            assert run.state == "QUEUED"
    finally:
        release.set()
        worker.join(timeout=5.0)

    assert stage_error[0] is None, stage_error[0]
    assert (work / "volume.bin").read_bytes() == data
    with SessionLocal() as db:
        staging_held = list(
            db.scalars(
                select(StorageReservation).where(
                    StorageReservation.state == "HELD", StorageReservation.run_id.is_(None)
                )
            )
        )
        assert staging_held == []


def test_import_copy_allows_concurrent_create_run_and_expire_reservations(
    client, headers, project_id, request_body, monkeypatch
):
    incoming = settings().import_root_paths[-1]
    source = incoming / "large.npy"
    source.write_bytes(npy_bytes(np.zeros((16, 16, 16), dtype="u1")))

    resp = client.post(
        f"/v1/projects/{project_id}/imports",
        headers=headers,
        json={"name": "large-copy", "mode": "copy", "source_path": str(source)},
    )
    assert resp.status_code == 202, resp.text

    entered = threading.Event()
    release = threading.Event()
    original_copy = resources_service._copy_file_safe

    def blocked_copy(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=5.0), "concurrent operations deadlocked waiting on import copy"
        return original_copy(*args, **kwargs)

    monkeypatch.setattr(resources_service, "_copy_file_safe", blocked_copy)

    import_result: list[int] = [0]
    import_error: list[BaseException | None] = [None]

    def run_import():
        try:
            import_result[0] = process_imports(settings())
        except BaseException as exc:  # pragma: no cover
            import_error[0] = exc

    worker = threading.Thread(target=run_import)
    worker.start()
    try:
        assert entered.wait(timeout=5.0)
        with SessionLocal() as db:
            held = list(db.scalars(select(StorageReservation).where(StorageReservation.state == "HELD")))
            assert len(held) == 1
            assert held[0].run_id is None
            assert held[0].expires_at is not None

        t0 = time.perf_counter()
        assert expire_reservations() == 0
        assert (time.perf_counter() - t0) < 1.0

        body = bounded_request(request_body)
        with SessionLocal() as db:
            t1 = time.perf_counter()
            run, _ = runs_service.create_run(
                db,
                project_id=project_id,
                actor="dev",
                payload=RunCreate(name="concurrent-during-import", **body),
                config=settings(),
                correlation_id="test",
            )
            db.commit()
            assert (time.perf_counter() - t1) < 1.0
            assert run.state == "QUEUED"
    finally:
        release.set()
        worker.join(timeout=5.0)

    assert import_error[0] is None, import_error[0]
    assert import_result[0] == 1
    with SessionLocal() as db:
        staging_held = list(
            db.scalars(
                select(StorageReservation).where(
                    StorageReservation.state == "HELD", StorageReservation.run_id.is_(None)
                )
            )
        )
        assert staging_held == []


def test_quota_enforced_during_in_flight_staging_and_over_budget_import(
    client, headers, project_id, request_body, monkeypatch, tmp_path
):
    # Stage a 100 MiB file on a simulated 400 MiB disk; a concurrent 320 MiB create_run must get 409.
    data = b"Q" * (1 << 20)
    rev_id, _ = _create_managed_revision(project_id, "quota.bin", data)

    # Simulate 325 MiB free: staging needs ~1 MiB, bounded_request needs 320 MiB -> fits when alone,
    # but if we reserve 10 MiB for staging (by mocking free=325 MiB and staging 10 MiB), 320 MiB is rejected.
    big_data = b"Q" * (10 << 20)
    big_rev_id, _ = _create_managed_revision(project_id, "big-quota.bin", big_data)
    monkeypatch.setattr("shutil.disk_usage", _fake_disk(325 << 20))

    entered = threading.Event()
    release = threading.Event()
    original_stage_stream = engine_service._stage_stream

    def blocked_stage_stream(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=5.0)
        return original_stage_stream(*args, **kwargs)

    monkeypatch.setattr(engine_service, "_stage_stream", blocked_stage_stream)

    work = tmp_path / "quota-stage" / "work"
    work.mkdir(parents=True, mode=0o700)
    body = bounded_request(request_body)
    # Build a READY plan before staging starts (325 MiB free >= 320 MiB needed).
    plan = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=body).json()
    assert plan["state"] == "READY", plan

    worker = threading.Thread(
        target=lambda: (
            lambda s: (engine_service.stage_inputs(s, project_id, work, {"big.bin": big_rev_id}), s.close())
        )(SessionLocal())
    )
    worker.start()
    try:
        assert entered.wait(timeout=5.0)
        with SessionLocal() as db:
            with pytest.raises(ApiError) as err:
                runs_service.create_run(
                    db,
                    project_id=project_id,
                    actor="dev",
                    payload=RunCreate(name="over-budget-during-stage", plan_id=plan["id"], **body),
                    config=settings(),
                    correlation_id="test",
                )
            assert err.value.status_code == 409
            assert err.value.code == "INSUFFICIENT_STORAGE"
    finally:
        release.set()
        worker.join(timeout=5.0)

    # Over-budget copy import is rejected with 409 INSUFFICIENT_STORAGE and leaves zero HELD reservations.
    monkeypatch.setattr("shutil.disk_usage", _fake_disk(0))
    incoming = settings().import_root_paths[-1]
    src = incoming / "tiny.npy"
    src.write_bytes(npy_bytes(np.ones((2, 2, 2), dtype="u1")))
    resp = client.post(
        f"/v1/projects/{project_id}/imports",
        headers=headers,
        json={"name": "over-budget", "mode": "copy", "source_path": str(src)},
    )
    assert resp.status_code == 202
    assert process_imports(settings()) == 0
    job = client.get(f"/v1/projects/{project_id}/imports/{resp.json()['id']}", headers=headers).json()
    assert job["state"] == "FAILED"
    assert "Insufficient unreserved space for import" in (job["error"] or "")
    with SessionLocal() as db:
        assert list(db.scalars(select(StorageReservation).where(StorageReservation.state == "HELD"))) == []
    _ = rev_id


def test_stage_inputs_checksum_mismatch_and_enospc_release_reservation_and_cleanup(
    client, project_id, monkeypatch, tmp_path
):
    data = b"hello-world" * 1024
    rev_id, src_path = _create_managed_revision(project_id, "check.bin", data)

    # 1. Checksum mismatch: mutate bytes keeping identical length.
    src_path.write_bytes(b"X" + data[1:])
    work = tmp_path / "bad-sha" / "work"
    work.mkdir(parents=True, mode=0o700)
    with SessionLocal() as session:
        with pytest.raises(ApiError) as err:
            engine_service.stage_inputs(session, project_id, work, {"check.bin": rev_id})
        assert err.value.status_code == 422
    with SessionLocal() as db:
        assert list(db.scalars(select(StorageReservation).where(StorageReservation.state == "HELD"))) == []

    # 2. ENOSPC during _stage_stream via engine.start removes staged folder and releases reservation.
    src_path.write_bytes(data)
    monkeypatch.setattr(settings(), "engine_sha256", "a" * 64)
    (settings().data_root / "engine").mkdir(mode=0o700, exist_ok=True)

    def raise_enospc(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(engine_service, "_stage_stream", raise_enospc)
    resp = client.post(
        f"/v1/projects/{project_id}/engine/runs",
        headers={"X-Studio-User": "dev", "Idempotency-Key": "enospc-retry-key"},
        json={"recipe": {}, "inputs": {"check.bin": rev_id}},
    )
    assert resp.status_code == 409, resp.text
    assert resp.json()["error"]["code"] == "INSUFFICIENT_STORAGE"
    with SessionLocal() as db:
        assert list(db.scalars(select(StorageReservation).where(StorageReservation.state == "HELD"))) == []
    # Partial staged run directory must be deleted.
    proj_engine_dir = engine_service.project_dir(project_id)
    assert list(proj_engine_dir.iterdir()) == []


def test_import_enospc_and_checksum_mismatch_cleanup_files_and_reservations(client, headers, project_id, monkeypatch):
    # 1. ENOSPC during _copy_file_safe removes partial managed directory and releases reservation.
    incoming = settings().import_root_paths[-1]
    src = incoming / "enospc.npy"
    src.write_bytes(npy_bytes(np.ones((4, 4, 4), dtype="u1")))
    resp = client.post(
        f"/v1/projects/{project_id}/imports",
        headers=headers,
        json={"name": "enospc-import", "mode": "copy", "source_path": str(src)},
    )
    assert resp.status_code == 202

    def raise_enospc(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(resources_service, "_copy_file_safe", raise_enospc)
        assert process_imports(settings()) == 0
    job = client.get(f"/v1/projects/{project_id}/imports/{resp.json()['id']}", headers=headers).json()
    assert job["state"] == "FAILED"
    assert "Insufficient space for import" in (job["error"] or "")
    assert not list(resources_service.managed_data_root(project_id).rglob("enospc.npy"))
    with SessionLocal() as db:
        assert list(db.scalars(select(StorageReservation).where(StorageReservation.state == "HELD"))) == []

    # 2. Checksum mismatch on upload import removes staged files and releases reservation.
    data = npy_bytes(np.ones((3, 3, 3), dtype="u1"))
    upload = upload_bytes(client, headers, project_id, "tampered.npy", data)
    with SessionLocal() as db:
        partial = Path(db.get(UploadSession, upload["id"]).partial_path)
    partial.write_bytes(data[:-1] + b"\xff")
    resp2 = client.post(
        f"/v1/projects/{project_id}/imports",
        headers=headers,
        json={"name": "tampered", "mode": "upload", "upload_id": upload["id"]},
    )
    assert resp2.status_code == 202
    assert process_imports(settings()) == 0
    assert not list(resources_service.managed_data_root(project_id).rglob("tampered.npy"))
    with SessionLocal() as db:
        assert list(db.scalars(select(StorageReservation).where(StorageReservation.state == "HELD"))) == []


def test_expired_staging_reservation_released_by_scheduler_and_long_copy_refreshes_lease(
    client, project_id, monkeypatch, tmp_path
):
    # 1. Crashed worker safety net: expired staging reservation (run_id=None) is released by expire_reservations.
    with SessionLocal() as db:
        stale = StorageReservation(
            project_id=project_id,
            run_id=None,
            bytes=10 << 20,
            state="HELD",
            expires_at=datetime.now(timezone.utc) - timedelta(seconds=5),
        )
        db.add(stale)
        db.commit()
        stale_id = stale.id
    assert expire_reservations() == 1
    with SessionLocal() as db:
        row = db.get(StorageReservation, stale_id)
        assert row.state == "RELEASED"
        assert row.released_at is not None

    # 2. Long copy refreshes expires_at when copy exceeds half the initial lease duration.
    monkeypatch.setattr(runs_service, "STAGING_RESERVATION_LEASE_SECONDS", 0.1)
    data = b"R" * (3 << 20)
    rev_id, _ = _create_managed_revision(project_id, "slow.bin", data)

    seen_expiries: list[datetime] = []
    original_stage_stream = engine_service._stage_stream

    def slow_stage_stream(source, destination, expected_size, *, on_progress=None):
        def wrapped_progress():
            if on_progress is not None:
                time.sleep(0.06)
                on_progress()
                with SessionLocal() as db:
                    rows = list(
                        db.scalars(
                            select(StorageReservation).where(
                                StorageReservation.state == "HELD", StorageReservation.run_id.is_(None)
                            )
                        )
                    )
                    if rows and rows[0].expires_at is not None:
                        seen_expiries.append(ensure_utc(rows[0].expires_at))

        return original_stage_stream(source, destination, expected_size, on_progress=wrapped_progress)

    monkeypatch.setattr(engine_service, "_stage_stream", slow_stage_stream)
    work = tmp_path / "lease-refresh" / "work"
    work.mkdir(parents=True, mode=0o700)
    with SessionLocal() as session:
        engine_service.stage_inputs(session, project_id, work, {"slow.bin": rev_id})
    assert len(seen_expiries) >= 2
    assert seen_expiries[-1] > seen_expiries[0]
