"""High-signal unit tests covering studio_api storage and service branches."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import io
import itertools
import json
import os
import signal
import socket
import sqlite3
import tarfile
import types
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import numpy as np
import pytest
from PIL import Image
from sqlalchemy.exc import IntegrityError
from studio_adapters.base import CompiledCommand, Observation, Publication
from studio_api import storage
from studio_api.db import SessionLocal
from studio_api.errors import ApiError
from studio_api.models import (
    Artifact,
    Attempt,
    IdempotencyRecord,
    ImportJob,
    LineageEdge,
    Project,
    Resource,
    ResourceLocation,
    ResourceRevision,
    RestoreJob,
    Run,
    StorageRoot,
)
from studio_api.schemas import (
    MAX_RESERVATION_BYTES,
    ArchiveCreate,
    ExperimentCreate,
    ImportCreate,
    ModelToolCreate,
    PinCreate,
    ReservationCreate,
    RestoreCreate,
    RuntimeProfileCreate,
    UploadInit,
)
from studio_api.services import (
    admin as admin_service,
)
from studio_api.services import (
    artifacts as artifacts_service,
)
from studio_api.services import (
    coverage as coverage_service,
)
from studio_api.services import (
    experiments as experiments_service,
)
from studio_api.services import (
    failure as failure_service,
)
from studio_api.services import (
    field_continue,
    flattening,
    idempotency,
    lasagna_binding,
    mesh_extraction,
    mesh_viewer,
    prepared_assets,
    science,
    storage_admin,
    worker_service,
)
from studio_api.services import (
    resources as resources_service,
)
from studio_api.services import (
    runs as runs_service,
)
from studio_api.services.paths import (
    managed_data_root,
    published_root,
    run_directories,
    run_output_path,
)
from studio_api.settings import settings


def _obs(
    execution_state: str = "EXITED",
    publication_state: str = "NONE",
    *,
    requested_goal: str | None = "field",
    publications: list | None = None,
) -> Observation:
    return Observation(
        execution_state=execution_state,
        requested_goal=requested_goal,
        publication_state=publication_state,
        numerical_state="UNMEASURED",
        physical_review="UNVALIDATED",
        progress={},
        publications=publications or [],
        receipts={},
    )


def _make_png(path: Path, *, mode: str = "RGB") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new(mode, (4, 4), color=128 if mode in {"L", "P"} else (10, 20, 30))
    if mode == "P":
        img.save(path, format="PNG")
    elif mode == "CMYK":
        img.save(path, format="TIFF")
    else:
        img.save(path, format="PNG")
    return path


def _make_zarr2(path: Path, shape=(4, 4, 4)) -> Path:
    level = path / "0"
    level.mkdir(parents=True, exist_ok=True)
    (path / ".zgroup").write_text(json.dumps({"zarr_format": 2}))
    (level / ".zarray").write_text(
        json.dumps(
            {
                "zarr_format": 2,
                "shape": list(shape),
                "chunks": [2, 2, 2],
                "dtype": "|u1",
                "compressor": None,
                "fill_value": 0,
                "order": "C",
                "filters": None,
            }
        )
    )
    return path


def _make_run_row(
    session,
    project_id: str,
    *,
    name: str = "unit-run",
    operation_id: str = "wf.run",
    state: str = "COMPLETED",
    frozen_request: dict | None = None,
    request: dict | None = None,
    updated_at: datetime | None = None,
) -> Run:
    run = Run(
        project_id=project_id,
        name=name,
        operation_id=operation_id,
        request=request or {},
        frozen_request=frozen_request or {},
        workspace_rel="workspaces/pending",
        state=state,
        execution_state=state,
        requested_goal="field",
        publication_state="PUBLISHED",
        numerical_state="CONVERGED",
        physical_review="UNVALIDATED",
        revision=1,
        created_by="dev",
    )
    session.add(run)
    session.flush()
    run.workspace_rel = f"workspaces/{run.id}"
    if updated_at is not None:
        run.updated_at = updated_at
    session.flush()
    return run


def _make_resource_revision(
    session,
    project_id: str,
    *,
    name: str = "res",
    kind: str = "file",
    status: str = "AVAILABLE",
    path: str = "/tmp/none",
    scheme: str = "managed",
    is_managed: bool = True,
    sha: str | None = None,
    size: int = 4,
    scientific_meta: dict | None = None,
    create_location: bool = True,
) -> tuple[Resource, ResourceRevision]:
    res = Resource(
        project_id=project_id,
        name=name,
        kind=kind,
        status=status,
        tags=[],
        created_by="dev",
    )
    session.add(res)
    session.flush()
    rev = ResourceRevision(
        resource_id=res.id,
        revision_no=1,
        content_sha256=sha or ("a" * 64),
        bytes=size,
        media_type="application/octet-stream",
        scientific_meta=scientific_meta
        if scientific_meta is not None
        else {"verification_scope": "FULL_FILE_SHA256", "resource_kind": kind},
        created_by="dev",
    )
    session.add(rev)
    session.flush()
    if create_location:
        session.add(
            ResourceLocation(
                revision_id=rev.id,
                scheme=scheme,
                path=path,
                size=size,
                verified_sha256=rev.content_sha256 if scheme != "remote" else None,
                is_managed=is_managed,
                read_only=True,
            )
        )
        session.flush()
    return res, rev


# ------------------------------------------------------------------ storage.py


def test_storage_product_response_detects_concurrent_mutation(tmp_path):
    target = tmp_path / "mesh.obj"
    target.write_bytes(b"v 0 0 0\n")
    stream = target.open("rb")
    response = storage.ProductResponse(stream, media_type="text/plain")

    async def receive():
        await asyncio.Event().wait()
        return {"type": "http.disconnect"}

    sent = []

    async def send(message):
        sent.append(message)

    # Mutate file size before streaming so checked_send catches the change.
    target.write_bytes(b"v 0 0 0\nv 1 1 1\n")
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/mesh.obj",
        "headers": [],
    }
    with pytest.raises(ValueError, match="Original changed during download"):
        asyncio.run(response(scope, receive, send))


def test_storage_secure_join_and_import_path_edge_cases(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(ApiError) as err:
        storage.secure_join(root, "missing/sub", must_exist=True)
    assert err.value.code == "NOT_FOUND"
    assert storage.secure_join(root, "missing/sub", must_exist=False) == (root / "missing/sub").resolve()

    with pytest.raises(ApiError) as err:
        storage.secure_import_path([root], "bad\x00path")
    assert err.value.code == "UNSAFE_PATH"

    with pytest.raises(ApiError) as err:
        storage.secure_import_path([root], "does-not-exist", must_exist=True)
    assert err.value.code == "IMPORT_NOT_FOUND"

    # Relative path with must_exist=False succeeds.
    matched_root, candidate = storage.secure_import_path([root], "newfile.bin", must_exist=False)
    assert matched_root == root.resolve()
    assert candidate == (root / "newfile.bin").resolve()

    # Hard-linked file is rejected.
    orig = root / "orig.bin"
    orig.write_bytes(b"payload")
    hard = root / "hard.bin"
    os.link(orig, hard)
    with pytest.raises(ApiError) as err:
        storage.secure_import_path([root], str(hard))
    assert err.value.code == "HARDLINK_REJECTED"


def test_storage_npy_npz_sqlite_json_image_obj_and_inspect_path(tmp_path, monkeypatch):
    # NPY v1.0, v2.0, unsupported version
    npy1 = tmp_path / "a.npy"
    np.save(npy1, np.zeros((2, 3), dtype=np.float32))
    assert storage.npy_header(npy1)["shape"] == [2, 3]

    npy2 = tmp_path / "b.npy"
    with npy2.open("wb") as handle:
        np.lib.format.write_array_header_2_0(handle, {"descr": "<f4", "fortran_order": False, "shape": (2, 2)})
    assert storage.npy_header(npy2)["shape"] == [2, 2]

    npy3 = tmp_path / "c.npy"
    npy3.write_bytes(b"\x93NUMPY\x03\x00\x00\x00")
    with pytest.raises(ApiError) as err:
        storage.npy_header(npy3)
    assert err.value.code == "UNSUPPORTED_NPY"

    # NPZ valid, absolute member, too many members, huge uncompressed size
    valid_npz = tmp_path / "ok.npz"
    np.savez(valid_npz, arr=np.ones((2, 2), dtype=np.uint8))
    manifest = storage.npz_manifest(valid_npz)
    assert manifest["kind"] == "npz" and len(manifest["members"]) == 1

    abs_npz = tmp_path / "abs.npz"
    with zipfile.ZipFile(abs_npz, "w") as zf:
        zf.writestr("/etc/passwd", b"x")
    with pytest.raises(ApiError) as err:
        storage.npz_manifest(abs_npz)
    assert err.value.code == "UNSAFE_ARCHIVE"

    fake_big = [types.SimpleNamespace(filename=f"m{i}.npy", file_size=1) for i in range(4097)]
    fake_zf = MagicMock()
    fake_zf.__enter__.return_value.infolist.return_value = fake_big
    monkeypatch.setattr(zipfile, "ZipFile", lambda *a, **kw: fake_zf)
    with pytest.raises(ApiError) as err:
        storage.npz_manifest(valid_npz)
    assert err.value.code == "ARCHIVE_TOO_LARGE" and err.value.status_code == 422

    fake_zf.__enter__.return_value.infolist.return_value = [
        types.SimpleNamespace(filename="huge.npy", file_size=(8 << 30) + 1)
    ]
    with pytest.raises(ApiError) as err:
        storage.npz_manifest(valid_npz)
    assert err.value.code == "ARCHIVE_TOO_LARGE" and err.value.status_code == 413
    monkeypatch.undo()

    # SQLite valid (with weird table name skipped) & error
    db_path = tmp_path / "ledger.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE items (id INT)")
    conn.execute('CREATE TABLE "bad-name" (id INT)')
    conn.execute("INSERT INTO items VALUES (1), (2)")
    conn.commit()
    conn.close()
    sq = storage.sqlite_manifest(db_path)
    assert sq["row_counts"] == {"items": 2}
    assert "bad-name" in sq["tables"]

    with pytest.raises(ApiError) as err:
        storage.sqlite_manifest(tmp_path / "missing.sqlite")
    assert err.value.code == "INVALID_SQLITE"

    # JSON receipt oversized & invalid
    big_json = tmp_path / "big.json"
    big_json.write_text('{"a": 1}')
    with pytest.raises(ApiError) as err:
        storage.json_receipt(big_json, limit=2)
    assert err.value.code == "RECEIPT_TOO_LARGE"
    bad_json = tmp_path / "bad.json"
    bad_json.write_bytes(b"\xff\xfe")
    with pytest.raises(ApiError) as err:
        storage.json_receipt(bad_json)
    assert err.value.code == "INVALID_JSON"

    # Image & OBJ metadata (including >2M line limit via fake path)
    png = _make_png(tmp_path / "pic.png")
    assert storage.image_metadata(png)["width"] == 4

    obj = tmp_path / "mesh.obj"
    obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    assert storage.obj_metadata(obj) == {"kind": "mesh_obj", "vertices": 3, "faces": 1}

    class _HugeObj:
        def open(self, *_a, **_kw):
            return io.StringIO("")  # replaced below

    class _HugeStream:
        def __enter__(self):
            return itertools.repeat("", 2_000_002)

        def __exit__(self, *_a):
            return False

    fake_obj = types.SimpleNamespace(open=lambda *_a, **_kw: _HugeStream())
    with pytest.raises(ApiError) as err:
        storage.obj_metadata(fake_obj)
    assert err.value.code == "MESH_TOO_LARGE"

    # inspect_path across file and directory types
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    (bundle_dir / "RUN.json").write_text(json.dumps({"status": "COMPLETE"}))
    assert storage.inspect_path(bundle_dir, max_bytes=1 << 20)["kind"] == "run_bundle"

    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    (plain_dir / "f.bin").write_bytes(b"123")
    assert storage.inspect_path(plain_dir, max_bytes=1 << 20)["kind"] == "directory"

    assert storage.inspect_path(npy1, max_bytes=1 << 20)["kind"] == "npy"
    assert storage.inspect_path(valid_npz, max_bytes=1 << 20)["kind"] == "npz"
    assert storage.inspect_path(db_path, max_bytes=1 << 20)["kind"] == "sqlite"
    assert storage.inspect_path(big_json, max_bytes=1 << 20)["kind"] == "json"
    assert storage.inspect_path(png, max_bytes=1 << 20)["kind"] == "image"
    assert storage.inspect_path(obj, max_bytes=1 << 20)["kind"] == "mesh_obj"

    tiff = tmp_path / "slice.tif"
    Image.new("L", (4, 4), color=7).save(tiff, format="TIFF")
    if "tifffile" not in os.sys.modules:
        pass
    try:
        import tifffile  # noqa: F401

        assert storage.inspect_path(tiff, max_bytes=1 << 20)["kind"] == "tiff"
    except ImportError:
        pass

    txt = tmp_path / "notes.txt"
    txt.write_text("hello")
    assert storage.inspect_path(txt, max_bytes=1 << 20)["kind"] == "file"

    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    assert storage.inspect_path(fifo, max_bytes=1 << 20) == {"kind": "unknown"}


def test_storage_tree_bytes_usage_and_remote_url_validation(tmp_path, monkeypatch):
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "a.bin").write_bytes(b"1234")
    (tree / "b.bin").write_bytes(b"5678")
    os.symlink(tree / "a.bin", tree / "link.bin")
    assert storage.tree_bytes(tree, max_bytes=100) == 8

    with pytest.raises(ApiError) as err:
        storage.tree_bytes(tree, max_bytes=5)
    assert err.value.code == "PAYLOAD_TOO_LARGE"

    monkeypatch.setattr(storage, "MAX_WALK_FILES", 1)
    with pytest.raises(ApiError) as err:
        storage.tree_bytes(tree, max_bytes=100)
    assert err.value.code == "TREE_TOO_LARGE"
    monkeypatch.undo()

    assert storage.free_bytes(tmp_path) > 0
    assert storage.usage(tmp_path)["total_bytes"] > 0
    assert storage.usage(tmp_path / "missing")["total_bytes"] == 0

    with pytest.raises(ApiError) as err:
        storage.validate_remote_url("https:///no-host", [])
    assert err.value.code == "INVALID_URL"

    assert storage.validate_remote_url("http://internal.local/data", ["internal.local"]) == "http://internal.local/data"

    # _public_host branches
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: (_ for _ in ()).throw(socket.gaierror("nope")))
    assert storage._public_host("unknown.invalid") is False
    with pytest.raises(ApiError) as err:
        storage.validate_remote_url("https://unknown.invalid/data", [])
    assert err.value.code == "SSRF_BLOCKED"

    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [(0, 0, 0, "", ("not-an-ip", 0))])
    assert storage._public_host("bad.invalid") is False

    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [(0, 0, 0, "", ("10.0.0.5", 0))])
    assert storage._public_host("private.invalid") is False

    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [(0, 0, 0, "", ("93.184.216.34", 0))])
    assert storage._public_host("example.com") is True
    assert storage.validate_remote_url("https://example.com/a", []) == "https://example.com/a"


# ------------------------------------------------------------------ services/science.py


def test_science_client_default_and_error_mappings(monkeypatch):
    saved = science._override
    try:
        science.use_client(None)
        if hasattr(science._LOCAL, "client"):
            delattr(science._LOCAL, "client")
        client1 = science._client()
        client2 = science._client()
        assert client1 is client2
        client1.close()

        class _FakeClient:
            def __init__(self, behavior):
                self.behavior = behavior

            def post(self, url, **kwargs):
                return self.behavior(url, kwargs)

        # HTTPError -> 503 SCIENCE_SERVICE_UNAVAILABLE
        def raise_http(*_a):
            raise httpx.ConnectError("down")

        science.use_client(_FakeClient(raise_http))
        with pytest.raises(ApiError) as err:
            science.call("probe.test")
        assert err.value.status_code == 503 and err.value.code == "SCIENCE_SERVICE_UNAVAILABLE"

        # Non-JSON 502 -> 503 SCIENCE_SERVICE_UNAVAILABLE
        science.use_client(_FakeClient(lambda *_: httpx.Response(502, text="bad gateway")))
        with pytest.raises(ApiError) as err:
            science.call("probe.test")
        assert err.value.status_code == 503

        # JSON without kind -> 503
        science.use_client(_FakeClient(lambda *_: httpx.Response(500, json={"detail": "oops"})))
        with pytest.raises(ApiError) as err:
            science.call("probe.test")
        assert err.value.status_code == 503 and "oops" in err.value.message

        # kind=api -> ApiError
        science.use_client(
            _FakeClient(lambda *_: httpx.Response(422, json={"kind": "api", "code": "BAD", "message": "m"}))
        )
        with pytest.raises(ApiError) as err:
            science.call("probe.test")
        assert err.value.status_code == 422 and err.value.code == "BAD"

        # kind=value -> ValueError
        science.use_client(_FakeClient(lambda *_: httpx.Response(422, json={"kind": "value", "message": "val err"})))
        with pytest.raises(ValueError, match="val err"):
            science.call("probe.test")

        # kind=io -> ScienceInputError (OSError subclass)
        science.use_client(_FakeClient(lambda *_: httpx.Response(422, json={"kind": "io", "message": "io err"})))
        with pytest.raises(science.ScienceInputError, match="io err"):
            science.call("probe.test")

        # call_bytes strips media type parameters
        science.use_client(
            _FakeClient(
                lambda *_: httpx.Response(
                    200, content=b"PNGDATA", headers={"content-type": "image/png; charset=binary"}
                )
            )
        )
        raw, media = science.call_bytes("mesh.render")
        assert raw == b"PNGDATA" and media == "image/png"
    finally:
        science.use_client(saved)


# ------------------------------------------------------------------ services/failure.py


def test_failure_diagnosis_events_stderr_and_signals(tmp_path):
    # Symlink events file ignored
    real_events = tmp_path / "real.events.jsonl"
    real_events.write_text('{"attempt": 1, "event": "error", "message": "x"}\n')
    sym_events = tmp_path / "out.events.jsonl"
    os.symlink(real_events, sym_events)
    assert failure_service._from_events(sym_events) is None

    # Malformed lines, multiple attempts, crash-only attempt, non-signal empty attempt
    ev = tmp_path / "run.events.jsonl"
    ev.write_text(
        "\n".join(
            [
                "{not-json",
                json.dumps({"attempt": "bad", "event": "error"}),
                json.dumps({"attempt": 1, "event": "error", "message": "old"}),
                json.dumps({"attempt": 2, "event": "crash", "signal": int(signal.SIGSEGV)}),
                json.dumps({"attempt": 1, "event": "error", "message": "stale"}),
            ]
        )
        + "\n"
    )
    diag = failure_service._from_events(ev)
    assert diag is not None and "SIGSEGV" in diag["message"] and diag["source"] == "events"

    ev_empty = tmp_path / "empty.events.jsonl"
    ev_empty.write_text(json.dumps({"attempt": 1, "event": "info"}) + "\n")
    assert failure_service._from_events(ev_empty) is None

    assert failure_service._signal_name(99999) == "99999"

    # Stderr symlink / empty / normal + signalled exit
    err_file = tmp_path / "stderr.log"
    err_file.write_text("  \n\n")
    assert failure_service._from_stderr(err_file) is None
    err_link = tmp_path / "stderr_link.log"
    os.symlink(err_file, err_link)
    assert failure_service._from_stderr(err_link) is None

    err_file.write_text("Traceback:\nRuntimeError: boom\n")
    combined = failure_service.diagnose_failure(None, str(err_file), -int(signal.SIGKILL))
    assert combined["source"] == "stderr"
    assert "SIGKILL" in combined["signal"]
    assert combined["exit_code"] == -int(signal.SIGKILL)

    only_exit = failure_service.diagnose_failure(None, None, 128 + int(signal.SIGTERM))
    assert only_exit["source"] == "exit" and only_exit["class"] == "failure"


# ------------------------------------------------------------------ services/idempotency.py


def test_idempotency_conflict_race_and_integrity_error(client, project_id, monkeypatch):
    with SessionLocal() as session:
        rec = idempotency.begin(session, "scope.a", "key-1", "digest-1")
        assert rec is not None
        session.commit()

        # In-flight (empty response) raises IDEMPOTENCY_RACE
        with pytest.raises(ApiError) as err:
            idempotency.begin(session, "scope.a", "key-1", "digest-1")
        assert err.value.code == "IDEMPOTENCY_RACE"

        # Different digest raises IDEMPOTENCY_CONFLICT
        with pytest.raises(ApiError) as err:
            idempotency.begin(session, "scope.a", "key-1", "digest-2")
        assert err.value.code == "IDEMPOTENCY_CONFLICT"

        # Store response, then replay returns record
        idempotency.store(session, rec, response_code=202, response={"ok": True}, resource_type="run", resource_id="r1")
        session.commit()
        replayed = idempotency.begin(session, "scope.a", "key-1", "digest-1")
        assert replayed.response == {"ok": True}

        # Simulate IntegrityError race: once with missing response -> IDEMPOTENCY_RACE, once with stored response -> returns existing
        orig_flush = session.flush
        calls = {"n": 0}

        def boom_flush(*a, **kw):
            calls["n"] += 1
            if calls["n"] == 1:
                raise IntegrityError("stmt", {}, Exception("unique"))
            return orig_flush(*a, **kw)

        monkeypatch.setattr(session, "flush", boom_flush)
        monkeypatch.setattr(idempotency, "lookup", lambda s, sc, k, d: None if calls["n"] == 0 else rec)
        found = idempotency.begin(session, "scope.a", "key-race", "digest-1")
        assert found is rec

        calls["n"] = 0
        empty_rec = IdempotencyRecord(
            scope="scope.a", key="key-race2", request_digest="d", response_code=202, response={}
        )
        monkeypatch.setattr(idempotency, "lookup", lambda s, sc, k, d: None if calls["n"] == 0 else empty_rec)
        with pytest.raises(ApiError) as err:
            idempotency.begin(session, "scope.a", "key-race2", "d")
        assert err.value.code == "IDEMPOTENCY_RACE"


# ------------------------------------------------------------------ services/artifacts.py


def test_artifacts_observation_states_rendering_array_and_preview_tile(client, project_id, monkeypatch, tmp_path):
    with SessionLocal() as session:
        run = _make_run_row(session, project_id, name="art-run")
        attempt = Attempt(run_id=run.id, attempt_no=1, action="start", state="EXITED", compiled={})
        session.add(attempt)
        session.flush()

        # _run_state branches
        obs_unverified = _obs(execution_state="COMPLETE", publication_state="UNVERIFIED")
        assert artifacts_service._run_state(obs_unverified, 0) == "EXITED_NO_RECEIPT"
        obs_exited_ok = _obs(execution_state="EXITED", publication_state="PUBLISHED")
        assert artifacts_service._run_state(obs_exited_ok, 0) == "COMPLETED"
        obs_exited_bad = _obs(execution_state="EXITED", publication_state="NONE")
        assert artifacts_service._run_state(obs_exited_bad, 1) == "EXITED_NO_RECEIPT"
        obs_custom = _obs(execution_state="CUSTOM_STATE", publication_state="NONE")
        assert artifacts_service._run_state(obs_custom, None) == "CUSTOM_STATE"

        # publish_run_bundle returns None with no verified artifacts
        assert artifacts_service.publish_run_bundle(session, run, attempt) is None

        # record_observation creates artifact, then second call updates existing artifact in place
        pub = Publication(
            kind="render", relative_path="img.png", sha256="b" * 64, bytes=10, schema=None, verified=False
        )
        obs1 = _obs(
            execution_state="COMPLETED",
            publication_state="PUBLISHED",
            requested_goal="render",
            publications=[pub],
        )
        r1 = artifacts_service.record_observation(session, run=run, attempt=attempt, observation=obs1, exit_code=0)
        assert r1["created"] == 1

        pub_verified = Publication(
            kind="render", relative_path="img.png", sha256="b" * 64, bytes=20, schema=None, verified=True
        )
        obs2 = _obs(execution_state="COMPLETED", publication_state="PUBLISHED", publications=[pub_verified])
        r2 = artifacts_service.record_observation(session, run=run, attempt=attempt, observation=obs2, exit_code=0)
        assert r2["created"] == 0

        # publish_run_bundle creates bundle then returns existing on second call
        bundle1 = artifacts_service.publish_run_bundle(session, run, attempt)
        bundle2 = artifacts_service.publish_run_bundle(session, run, attempt)
        assert bundle1 is not None and bundle1.id == bundle2.id

        # artifact_path missing relative_path & directory rejection
        out = run_output_path(run.id)
        out.mkdir(parents=True, exist_ok=True)
        (out / "subdir").mkdir(exist_ok=True)
        empty_art = Artifact(project_id=project_id, run_id=run.id, kind="x", relative_path="", sha256="c" * 64, bytes=0)
        with pytest.raises(ApiError) as err:
            artifacts_service.artifact_path(empty_art, run)
        assert err.value.code == "ARTIFACT_MISSING"

        dir_art = Artifact(
            project_id=project_id, run_id=run.id, kind="x", relative_path="subdir", sha256="c" * 64, bytes=0
        )
        with pytest.raises(ApiError) as err:
            artifacts_service.artifact_path(dir_art, run, allow_directory=False)
        assert err.value.code == "ARTIFACT_NOT_A_FILE"
        assert artifacts_service.artifact_path(dir_art, run, allow_directory=True) == (out / "subdir").resolve()

        # render_artifact: palette image converted to RGB, unsupported suffix 415, too large 413
        _make_png(out / "pal.png", mode="P")
        pal_art = Artifact(
            project_id=project_id, run_id=run.id, kind="render", relative_path="pal.png", sha256="d" * 64, bytes=10
        )
        data, media = artifacts_service.render_artifact(pal_art, run)
        assert media == "image/png" and data.startswith(b"\x89PNG")

        (out / "note.txt").write_text("hi")
        txt_art = Artifact(
            project_id=project_id, run_id=run.id, kind="log", relative_path="note.txt", sha256="e" * 64, bytes=2
        )
        with pytest.raises(ApiError) as err:
            artifacts_service.render_artifact(txt_art, run)
        assert err.value.code == "NOT_RENDERABLE"

        monkeypatch.setattr(artifacts_service, "MAX_RENDER_BYTES", 1)
        with pytest.raises(ApiError) as err:
            artifacts_service.render_artifact(pal_art, run)
        assert err.value.code == "ARTIFACT_TOO_LARGE"
        monkeypatch.undo()

        # array_info: non-dir, corrupt zarr, valid zarr
        with pytest.raises(ApiError) as err:
            artifacts_service.array_info(out / "note.txt")
        assert err.value.code == "NOT_A_ZARR_STORE"
        with pytest.raises(ApiError) as err:
            artifacts_service.array_info(out / "subdir")
        assert err.value.code == "NOT_A_ZARR_STORE"
        zarr_dir = _make_zarr2(out / "vol.zarr")
        info = artifacts_service.array_info(zarr_dir, level="0")
        assert info["shape_zyx"] == [4, 4, 4] and info["levels"] == ["0"]

        # preview_tile error & success branches
        monkeypatch.setattr(httpx, "post", lambda *a, **kw: (_ for _ in ()).throw(httpx.ConnectError("down")))
        with pytest.raises(ApiError) as err:
            artifacts_service.preview_tile(zarr_dir, level="0", plane="xy", index=0, window=(0, 4, 0, 4))
        assert err.value.status_code == 503

        monkeypatch.setattr(httpx, "post", lambda *a, **kw: httpx.Response(401, json={"detail": "denied"}))
        with pytest.raises(ApiError) as err:
            artifacts_service.preview_tile(zarr_dir, level="0", plane="xy", index=0, window=(0, 4, 0, 4))
        assert err.value.status_code == 503

        monkeypatch.setattr(httpx, "post", lambda *a, **kw: httpx.Response(422, json={"detail": "bad slice"}))
        with pytest.raises(ApiError) as err:
            artifacts_service.preview_tile(zarr_dir, level="0", plane="xy", index=0, window=(0, 4, 0, 4))
        assert err.value.status_code == 422 and err.value.message == "bad slice"

        monkeypatch.setattr(httpx, "post", lambda *a, **kw: httpx.Response(302, text="redirect"))
        with pytest.raises(ApiError) as err:
            artifacts_service.preview_tile(zarr_dir, level="0", plane="xy", index=0, window=(0, 4, 0, 4))
        assert err.value.status_code == 502

        monkeypatch.setattr(httpx, "post", lambda *a, **kw: httpx.Response(200, content=b"TILEPNG"))
        assert (
            artifacts_service.preview_tile(zarr_dir, level="0", plane="xy", index=0, window=(0, 4, 0, 4)) == b"TILEPNG"
        )


# ------------------------------------------------------------------ services/storage_admin.py


def test_storage_admin_edge_cases(client, project_id, tmp_path, monkeypatch):
    # _tree_bytes skips symlinked dirs and files
    assert storage_admin._tree_bytes(tmp_path / "absent") == 0
    tree = tmp_path / "wt"
    (tree / "sub").mkdir(parents=True)
    (tree / "sub" / "f.bin").write_bytes(b"12345")
    os.symlink(tree / "sub" / "f.bin", tree / "sub" / "sym.bin")
    other = tmp_path / "other"
    other.mkdir()
    (other / "x.bin").write_bytes(b"99999999")
    os.symlink(other, tree / "symdir")
    assert storage_admin._tree_bytes(tree) == 5

    with SessionLocal() as session:
        # reserve errors: unknown run, too large (bypassing pydantic via SimpleNamespace)
        with pytest.raises(ApiError) as err:
            storage_admin.reserve(
                session,
                project_id=project_id,
                actor="dev",
                payload=ReservationCreate(bytes=1024, run_id="no-such-run"),
                correlation_id="c1",
            )
        assert err.value.code == "RUN_NOT_FOUND"

        with pytest.raises(ApiError) as err:
            storage_admin.reserve(
                session,
                project_id=project_id,
                actor="dev",
                payload=types.SimpleNamespace(run_id=None, bytes=MAX_RESERVATION_BYTES + 1, ttl_seconds=60),
                correlation_id="c1",
            )
        assert err.value.code == "RESERVATION_TOO_LARGE"

        rec = storage_admin.reserve(
            session,
            project_id=project_id,
            actor="dev",
            payload=ReservationCreate(bytes=2048),
            correlation_id="c1",
        )
        released = storage_admin.release(
            session, project_id=project_id, reservation_id=rec.id, actor="dev", correlation_id="c1"
        )
        assert released.state == "RELEASED"
        # Re-releasing already-released reservation is safe
        released2 = storage_admin.release(
            session, project_id=project_id, reservation_id=rec.id, actor="dev", correlation_id="c1"
        )
        assert released2.state == "RELEASED"

        with pytest.raises(ApiError) as err:
            storage_admin.release(
                session, project_id=project_id, reservation_id="missing", actor="dev", correlation_id=""
            )
        assert err.value.code == "RESERVATION_NOT_FOUND"

        # create_pin / delete_pin edge cases
        with pytest.raises(ApiError) as err:
            storage_admin.create_pin(
                session, project_id=project_id, actor="dev", payload=PinCreate(revision_id="missing"), correlation_id=""
            )
        assert err.value.code == "REVISION_NOT_FOUND"

        other_proj = Project(slug="other-proj-pin", name="Other", created_by="dev")
        session.add(other_proj)
        session.flush()
        _, other_rev = _make_resource_revision(session, other_proj.id, name="other")
        with pytest.raises(ApiError) as err:
            storage_admin.create_pin(
                session,
                project_id=project_id,
                actor="dev",
                payload=PinCreate(revision_id=other_rev.id),
                correlation_id="",
            )
        assert err.value.code == "FORBIDDEN"

        _, rev = _make_resource_revision(session, project_id, name="mine")
        pin1 = storage_admin.create_pin(
            session,
            project_id=project_id,
            actor="dev",
            payload=PinCreate(revision_id=rev.id, reason="keep"),
            correlation_id="",
        )
        pin2 = storage_admin.create_pin(
            session,
            project_id=project_id,
            actor="dev",
            payload=PinCreate(revision_id=rev.id, reason="dup"),
            correlation_id="",
        )
        assert pin1.id == pin2.id
        storage_admin.delete_pin(session, project_id=project_id, pin_id=pin1.id, actor="dev", correlation_id="")
        session.flush()
        with pytest.raises(ApiError) as err:
            storage_admin.delete_pin(session, project_id=project_id, pin_id=pin1.id, actor="dev", correlation_id="")
        assert err.value.code == "PIN_NOT_FOUND"

        # apply_retention refuses path outside managed workspaces/cache and skips already-deleted candidate
        monkeypatch.setattr(
            storage_admin,
            "retention_preview",
            lambda *a, **kw: {
                "dry_run": True,
                "grace_days": 0,
                "candidates": [{"kind": "workspace", "path": "/etc", "bytes": 10}],
                "protected": [],
                "candidate_bytes": 10,
                "active_runs": [],
            },
        )
        with pytest.raises(ApiError) as err:
            storage_admin.apply_retention(
                session, project_id=project_id, actor="dev", grace_days=0, include_cache=False, correlation_id=""
            )
        assert err.value.code == "UNSAFE_RETENTION_PATH"

        gone_ws = settings().data_root / "workspaces" / "already-gone"
        monkeypatch.setattr(
            storage_admin,
            "retention_preview",
            lambda *a, **kw: {
                "dry_run": True,
                "grace_days": 0,
                "candidates": [{"kind": "workspace", "path": str(gone_ws), "bytes": 10}],
                "protected": [],
                "candidate_bytes": 10,
                "active_runs": [],
            },
        )
        res = storage_admin.apply_retention(
            session, project_id=project_id, actor="dev", grace_days=0, include_cache=False, correlation_id=""
        )
        assert res["removed"] == 0 and res["freed_bytes"] == 0

        # storage_roots_seed updates existing rows cleanly
        storage_admin.storage_roots_seed(session, settings())
        assert session.query(StorageRoot).count() >= 6


# ------------------------------------------------------------------ services/resources.py


def test_resources_uploads_policies_detection_and_tree_helpers(client, project_id, tmp_path, monkeypatch):
    with SessionLocal() as session:
        # Unsafe upload filename
        for bad in ("../a.bin", ".hidden", "sub/a.bin"):
            with pytest.raises(ApiError) as err:
                resources_service.begin_upload(
                    session, project_id=project_id, actor="dev", payload=UploadInit(filename=bad, expected_bytes=4)
                )
            assert err.value.code == "UNSAFE_FILENAME"

        # Upload append & finish errors
        up = resources_service.begin_upload(
            session,
            project_id=project_id,
            actor="dev",
            payload=UploadInit(filename="ok.bin", expected_bytes=4, expected_sha256="0" * 64),
        )
        session.commit()

        with pytest.raises(ApiError) as err:
            resources_service.append_upload(session, up, offset=1, data=b"ab")
        assert err.value.code == "UPLOAD_OFFSET"

        with pytest.raises(ApiError) as err:
            resources_service.append_upload(session, up, offset=0, data=b"12345")
        assert err.value.code == "UPLOAD_TOO_LARGE"

        # Incomplete finish
        with pytest.raises(ApiError) as err:
            resources_service.finish_upload(session, up)
        assert err.value.code == "UPLOAD_INCOMPLETE"

        # Write 2 bytes then truncate file below committed offset
        resources_service.append_upload(session, up, offset=0, data=b"ab")
        Path(up.partial_path).write_bytes(b"a")
        with pytest.raises(ApiError) as err:
            resources_service.append_upload(session, up, offset=2, data=b"cd")
        assert err.value.code == "UPLOAD_INCOMPLETE"

        # Restore file & finish with wrong hash -> UPLOAD_HASH_MISMATCH
        Path(up.partial_path).write_bytes(b"ab")
        resources_service.append_upload(session, up, offset=2, data=b"cd")
        with pytest.raises(ApiError) as err:
            resources_service.finish_upload(session, up)
        assert err.value.code == "UPLOAD_HASH_MISMATCH"

        # Fix hash, finish, then appending/finishing closed upload fails
        up.expected_sha256 = hashlib.sha256(b"abcd").hexdigest()
        session.commit()
        resources_service.finish_upload(session, up)
        assert up.state == "COMPLETE"
        with pytest.raises(ApiError) as err:
            resources_service.append_upload(session, up, offset=4, data=b"")
        assert err.value.code == "UPLOAD_CLOSED"
        with pytest.raises(ApiError) as err:
            resources_service.finish_upload(session, up)
        assert err.value.code == "UPLOAD_CLOSED"

        # _check_import_policy & create_import_job validation branches
        cfg = settings()
        native_cfg = cfg.model_copy(update={"native_only": True})
        with pytest.raises(ApiError) as err:
            resources_service._check_import_policy("prepared_assets", None, False, native_cfg)
        assert err.value.code == "PREPARATION_UNAVAILABLE"

        with pytest.raises(ApiError) as err:
            resources_service._check_import_policy("remote", None, True, cfg)
        assert err.value.code == "SOURCE_REQUIRED"

        with pytest.raises(ApiError) as err:
            resources_service._check_import_policy(
                "remote", "https://example.com/a", True, cfg.model_copy(update={"allow_remote_imports": False})
            )
        assert err.value.code == "REMOTE_IMPORTS_DISABLED"

        with pytest.raises(ApiError) as err:
            resources_service._check_import_policy(
                "remote", "https://example.com/a", False, cfg.model_copy(update={"allow_remote_imports": True})
            )
        assert err.value.code == "METADATA_CONFIRMATION_REQUIRED"

        with pytest.raises(ApiError) as err:
            resources_service.create_import_job(
                session,
                project_id=project_id,
                actor="dev",
                payload=ImportCreate(name="reg", mode="register", source_path=None),
                config=cfg,
                correlation_id="",
            )
        assert err.value.code == "SOURCE_REQUIRED"

        with pytest.raises(ApiError) as err:
            resources_service.create_import_job(
                session,
                project_id=project_id,
                actor="dev",
                payload=ImportCreate(name="up", mode="upload", upload_id="missing"),
                config=cfg,
                correlation_id="",
            )
        assert err.value.code == "UPLOAD_NOT_FOUND"

        open_up = resources_service.begin_upload(
            session, project_id=project_id, actor="dev", payload=UploadInit(filename="open.bin", expected_bytes=4)
        )
        session.commit()
        with pytest.raises(ApiError) as err:
            resources_service.create_import_job(
                session,
                project_id=project_id,
                actor="dev",
                payload=ImportCreate(name="up", mode="upload", upload_id=open_up.id),
                config=cfg,
                correlation_id="",
            )
        assert err.value.code == "UPLOAD_INCOMPLETE"

        with pytest.raises(ApiError) as err:
            resources_service.create_import_job(
                session,
                project_id=project_id,
                actor="dev",
                payload=types.SimpleNamespace(
                    mode="bogus", source_path=None, source_url=None, acknowledge_metadata_only=False
                ),
                config=cfg,
                correlation_id="",
            )
        assert err.value.code == "INVALID_MODE"

    # _detect_kind & _geometry_from_inspection
    assert (
        resources_service._detect_kind({"kind": "json", "payload": {"files": []}}, None, Path("a.json"))
        == "bundle_manifest"
    )
    assert (
        resources_service._detect_kind({"kind": "json", "payload": {"multiscales": []}}, None, Path("a.json"))
        == "zarr_descriptor"
    )
    assert (
        resources_service._detect_kind({"kind": "json", "payload": {"filaments": []}}, None, Path("a.json"))
        == "afv_descriptor"
    )
    assert resources_service._geometry_from_inspection("ct", {"shape": [4, 4]}, "a" * 64) is None
    geom = resources_service._geometry_from_inspection("field_array", {"shape": [2, 3, 4], "dtype": "<f4"}, "a" * 64)
    assert geom is not None and geom.shape_zyx == [2, 3, 4]
    assert resources_service._geometry_from_inspection("field_array", {"shape": [2, 3]}, "a" * 64) is None
    assert resources_service._geometry_from_inspection("mesh", {}, "a" * 64) is None

    # _tree_files, _copy_file_safe, _copy_tree_safe errors
    bad_dir = tmp_path / "bad_tree"
    bad_dir.mkdir()
    os.symlink(tmp_path, bad_dir / "symdir")
    with pytest.raises(ApiError) as err:
        list(resources_service._tree_files(bad_dir, max_bytes=100))
    assert err.value.code == "SYMLINK_REJECTED"

    bad_file_dir = tmp_path / "bad_file_tree"
    bad_file_dir.mkdir()
    real_f = tmp_path / "r.bin"
    real_f.write_bytes(b"123456")
    os.symlink(real_f, bad_file_dir / "s.bin")
    with pytest.raises(ApiError) as err:
        list(resources_service._tree_files(bad_file_dir, max_bytes=100))
    assert err.value.code == "SYMLINK_REJECTED"

    fifo_dir = tmp_path / "fifo_tree"
    fifo_dir.mkdir()
    os.mkfifo(fifo_dir / "p")
    with pytest.raises(ApiError) as err:
        list(resources_service._tree_files(fifo_dir, max_bytes=100))
    assert err.value.code == "UNSUPPORTED_PAYLOAD"

    size_dir = tmp_path / "size_tree"
    size_dir.mkdir()
    (size_dir / "x.bin").write_bytes(b"123456")
    with pytest.raises(ApiError) as err:
        list(resources_service._tree_files(size_dir, max_bytes=2))
    assert err.value.code == "PAYLOAD_TOO_LARGE"

    # _copy_file_safe & _copy_tree_safe
    dst_file = tmp_path / "existing.bin"
    dst_file.write_bytes(b"x")
    with pytest.raises(ApiError) as err:
        resources_service._copy_file_safe(real_f, dst_file, max_bytes=100)
    assert err.value.code == "TARGET_EXISTS"
    with pytest.raises(ApiError) as err:
        resources_service._copy_file_safe(real_f, tmp_path / "too_big.bin", max_bytes=2)
    assert err.value.code == "PAYLOAD_TOO_LARGE"

    dst_tree = tmp_path / "copied_tree"
    sha, copied, entries = resources_service._copy_tree_safe(size_dir, dst_tree, max_bytes=100)
    assert copied == 6 and len(entries) == 1
    with pytest.raises(ApiError) as err:
        resources_service._copy_tree_safe(size_dir, dst_tree, max_bytes=100)
    assert err.value.code == "TARGET_EXISTS"
    with pytest.raises(ApiError) as err:
        resources_service._copy_tree_safe(bad_dir, tmp_path / "copy_symdir", max_bytes=100)
    assert err.value.code == "SYMLINK_REJECTED"
    with pytest.raises(ApiError) as err:
        resources_service._copy_tree_safe(bad_file_dir, tmp_path / "copy_symfile", max_bytes=100)
    assert err.value.code == "SYMLINK_REJECTED"

    # _verify_bundle_manifest branches
    mdir = tmp_path / "manifest_dir"
    mdir.mkdir()
    mpath = mdir / "manifest.json"
    (mdir / "good.bin").write_bytes(b"ok")
    good_sha = hashlib.sha256(b"ok").hexdigest()
    ok, _ = resources_service._verify_bundle_manifest(mpath, {"files": "not-a-list"}, max_bytes=100)
    assert not ok
    ok, _ = resources_service._verify_bundle_manifest(mpath, {"files": [123]}, max_bytes=100)
    assert not ok
    ok, res = resources_service._verify_bundle_manifest(
        mpath,
        {
            "files": [
                {"path": "good.bin", "sha256": good_sha},
                {"path": "good.bin", "sha256": "0" * 64},
                {"path": "../escape.bin"},
            ]
        },
        max_bytes=100,
    )
    assert not ok and [r["status"] for r in res] == ["OK", "HASH_MISMATCH", "MISSING_OR_UNSAFE"]
    ok, _ = resources_service._verify_bundle_manifest(mpath, {"files": [{"path": "good.bin"}]}, max_bytes=1)
    assert not ok


def test_resources_import_processing_verification_and_lineage(client, project_id, monkeypatch):
    cfg = settings()
    incoming = cfg.import_root_paths[-1]
    incoming.mkdir(parents=True, exist_ok=True)

    with SessionLocal() as session:
        # 1. Remote import job
        remote_cfg = cfg.model_copy(
            update={"allow_remote_imports": True, "remote_import_allowlist": "files.example.org"}
        )
        monkeypatch.setattr(storage, "_public_host", lambda _h: True)
        remote_job = resources_service.create_import_job(
            session,
            project_id=project_id,
            actor="dev",
            payload=ImportCreate(
                name="remote-ct",
                mode="remote",
                source_url="https://user:pass@files.example.org/vol?token=secret",
                acknowledge_metadata_only=True,
            ),
            config=remote_cfg,
            correlation_id="",
        )
        remote_res = resources_service.process_import_job(session, remote_job, remote_cfg, correlation_id="")
        session.flush()
        assert remote_res.status == "REMOTE_UNVERIFIED"
        remote_rev = session.query(ResourceRevision).filter_by(resource_id=remote_res.id).one()

        # Credentials & query stripped in resource_source
        src_info = resources_service.resource_source(session, remote_res, remote_rev, include_paths=True)
        assert src_info == {"kind": "remote", "uri": "https://files.example.org/vol"}
        assert resources_service.resource_source(session, remote_res, None, include_paths=True) == {
            "kind": "unknown",
            "uri": None,
        }

        # resolve_revision_path refuses REMOTE_UNVERIFIED first, and REMOTE_MATERIALIZATION_REQUIRED when AVAILABLE
        with pytest.raises(ApiError) as err:
            resources_service.resolve_revision_path(session, project_id, remote_rev.id)
        assert err.value.code == "RESOURCE_NOT_AVAILABLE"
        remote_res.status = "AVAILABLE"
        with pytest.raises(ApiError) as err:
            resources_service.resolve_revision_path(session, project_id, remote_rev.id)
        assert err.value.code == "REMOTE_MATERIALIZATION_REQUIRED"
        remote_res.status = "REMOTE_UNVERIFIED"

        # verify_revision on remote -> REMOTE_UNVERIFIED
        ver = resources_service.verify_revision(session, remote_rev, "dev", "")
        assert ver.status == "REMOTE_UNVERIFIED"

        # 2. Register kind_hint mismatch fails & sets job FAILED
        txt = incoming / "sample.txt"
        txt.write_text("hello")
        bad_job = resources_service.create_import_job(
            session,
            project_id=project_id,
            actor="dev",
            payload=ImportCreate(name="mismatch", mode="register", source_path=str(txt), kind_hint="mesh"),
            config=cfg,
            correlation_id="",
        )
        with pytest.raises(ApiError) as err:
            resources_service.process_import_job(session, bad_job, cfg, correlation_id="")
        assert err.value.code == "IMPORT_KIND_MISMATCH"
        assert bad_job.state == "FAILED"

        # 3. Register bundle_manifest with missing member -> QUARANTINED
        bman = incoming / "bad_bundle.json"
        bman.write_text(json.dumps({"files": [{"path": "missing.bin", "sha256": "0" * 64}]}))
        bjob = resources_service.create_import_job(
            session,
            project_id=project_id,
            actor="dev",
            payload=ImportCreate(name="bad-bundle", mode="register", source_path=str(bman)),
            config=cfg,
            correlation_id="",
        )
        bres = resources_service.process_import_job(session, bjob, cfg, correlation_id="")
        session.flush()
        assert bres.status == "QUARANTINED"
        brev = session.query(ResourceRevision).filter_by(resource_id=bres.id).one()
        with pytest.raises(ApiError) as err:
            resources_service.resolve_revision_path(session, project_id, brev.id)
        assert err.value.code == "RESOURCE_NOT_AVAILABLE"

        # 4. Register run_bundle directory + copy directory + verify_revision on managed dir/missing/oversized
        rdir = incoming / "my_run_bundle"
        rdir.mkdir()
        (rdir / "RUN.json").write_text(json.dumps({"status": "COMPLETE"}))
        rjob = resources_service.create_import_job(
            session,
            project_id=project_id,
            actor="dev",
            payload=ImportCreate(name="run-bundle-reg", mode="register", source_path=str(rdir)),
            config=cfg,
            correlation_id="",
        )
        rres = resources_service.process_import_job(session, rjob, cfg, correlation_id="")
        session.flush()
        assert rres.kind == "run_bundle" and rres.status == "AVAILABLE"

        cjob = resources_service.create_import_job(
            session,
            project_id=project_id,
            actor="dev",
            payload=ImportCreate(name="run-bundle-copy", mode="copy", source_path=str(rdir)),
            config=cfg,
            correlation_id="",
        )
        cres = resources_service.process_import_job(session, cjob, cfg, correlation_id="")
        session.flush()
        crev = session.query(ResourceRevision).filter_by(resource_id=cres.id).one()
        assert resources_service.verify_revision(session, crev, "dev", "").status == "VERIFIED"

        # Mutate managed dir -> MISMATCH; remove managed dir -> MISSING
        cloc = session.query(ResourceLocation).filter_by(revision_id=crev.id).one()
        (Path(cloc.path) / "RUN.json").write_text('{"changed": true}')
        assert resources_service.verify_revision(session, crev, "dev", "").status == "MISMATCH"
        import shutil

        shutil.rmtree(cloc.path)
        assert resources_service.verify_revision(session, crev, "dev", "").status == "MISSING"

        # 5. Copy file -> verify METADATA_ONLY when > HASH_FULL_LIMIT, and revision_scope legacy mapping
        cfjob = resources_service.create_import_job(
            session,
            project_id=project_id,
            actor="dev",
            payload=ImportCreate(name="copied-file", mode="copy", source_path=str(txt)),
            config=cfg,
            correlation_id="",
        )
        cfres = resources_service.process_import_job(session, cfjob, cfg, correlation_id="")
        session.flush()
        cfrev = session.query(ResourceRevision).filter_by(resource_id=cfres.id).one()
        cfloc = session.query(ResourceLocation).filter_by(revision_id=cfrev.id).one()

        monkeypatch.setattr(resources_service, "HASH_FULL_LIMIT", 1)
        assert resources_service.verify_revision(session, cfrev, "dev", "").status == "METADATA_ONLY"
        monkeypatch.undo()

        # Legacy revision_scope: FULL_TREE_SHA256 on managed copy file under <res_id>/r1/<name>
        cfrev.scientific_meta = {**cfrev.scientific_meta, "verification_scope": "FULL_TREE_SHA256"}
        assert resources_service.revision_scope(cfrev, Path(cfloc.path)) == "FULL_FILE_SHA256"

        # 6. _registered_dependencies error branches (remote URL / remote provenance)
        bad_las = incoming / "bad.lasagna.json"
        bad_las.write_text("{}")
        las_insp = {
            "kind": "json",
            "payload": {
                "version": 2,
                "groups": {
                    "nx": {"zarr": "https://remote/nx"},
                    "ny": {"zarr": "ny"},
                    "cos": {"zarr": "cos"},
                    "grad_mag": {"zarr": "gm"},
                },
            },
        }
        with pytest.raises(ApiError) as err:
            resources_service._registered_dependencies(bad_las, las_insp, cfg, [incoming])
        assert err.value.code == "SERVER_ASSET_LOCAL_REQUIRED"

        # 7. _check_registered_payload & resolve_revision_path errors
        with pytest.raises(ApiError) as err:
            resources_service.resolve_revision_path(session, project_id, "missing-rev")
        assert err.value.code == "REVISION_NOT_FOUND"

        _, noloc_rev = _make_resource_revision(session, project_id, name="noloc", create_location=False)
        with pytest.raises(ApiError) as err:
            resources_service.resolve_revision_path(session, project_id, noloc_rev.id)
        assert err.value.code == "LOCATION_MISSING"

        # Unverified registered payload -> METADATA_ONLY in verify_revision
        _, unv_rev = _make_resource_revision(
            session,
            project_id,
            name="unv",
            path=str(txt.resolve()),
            scheme="local",
            is_managed=False,
            scientific_meta={"verification_scope": "METADATA_ONLY"},
        )
        assert resources_service.verify_revision(session, unv_rev, "dev", "").status == "METADATA_ONLY"

        # Missing registered payload -> MISSING in verify_revision
        _, miss_rev = _make_resource_revision(
            session,
            project_id,
            name="miss",
            path=str((incoming / "gone.bin").resolve()),
            scheme="local",
            is_managed=False,
        )
        assert resources_service.verify_revision(session, miss_rev, "dev", "").status == "MISSING"

        # 8. Streaming field fallback in resource_source & lineage filtering across projects
        sf_res, sf_rev = _make_resource_revision(
            session, project_id, name="sf", kind="field_zarr", create_location=False
        )
        sf_dir = managed_data_root(project_id) / sf_res.id
        sf_dir.mkdir(parents=True, exist_ok=True)
        sf_file = sf_dir / "stream.json"
        sf_raw = json.dumps({"source": {"base_url": "https://example.org/field.zarr"}}).encode()
        sf_file.write_bytes(sf_raw)
        sf_rev.content_sha256 = hashlib.sha256(sf_raw).hexdigest()
        sf_rev.scientific_meta = {"inspection": {"streaming_field": True}}
        session.add(
            ResourceLocation(
                revision_id=sf_rev.id, scheme="managed", path=str(sf_file), size=len(sf_raw), is_managed=True
            )
        )
        session.flush()
        sf_src = resources_service.resource_source(session, sf_res, sf_rev, include_paths=True)
        assert sf_src == {"kind": "remote", "uri": "https://example.org/field.zarr"}

        # Lineage filters cross-project revisions
        other_p = Project(slug="lin-other", name="Other", created_by="dev")
        session.add(other_p)
        session.flush()
        _, other_rev = _make_resource_revision(session, other_p.id, name="foreign")
        session.add(
            LineageEdge(parent_revision_id=cfrev.id, child_revision_id=sf_rev.id, relation="derived", detail={})
        )
        session.add(
            LineageEdge(parent_revision_id=other_rev.id, child_revision_id=sf_rev.id, relation="foreign", detail={})
        )
        session.flush()
        lin = resources_service.lineage(session, project_id, sf_rev.id)
        assert [p["revision_id"] for p in lin["parents"]] == [cfrev.id]


# ------------------------------------------------------------------ services/worker_service.py


def test_worker_service_registration_claim_reattach_complete_and_stale(client, project_id, monkeypatch):
    cfg = settings()
    with SessionLocal() as session:
        # Bad bootstrap token
        with pytest.raises(ApiError) as err:
            worker_service.register_worker(
                session, name="w1", hostname="h", capabilities={}, bootstrap_token="wrong", config=cfg
            )
        assert err.value.code == "WORKER_BOOTSTRAP_DENIED"

        # Register & re-register existing worker updates fields
        w, tok1 = worker_service.register_worker(
            session,
            name="w1",
            hostname="h1",
            capabilities={"attempt_logs": True},
            bootstrap_token=cfg.worker_token,
            config=cfg,
        )
        w2, tok2 = worker_service.register_worker(
            session,
            name="w1",
            hostname="h2",
            capabilities={"attempt_logs": True},
            bootstrap_token=cfg.worker_token,
            config=cfg,
        )
        assert w.id == w2.id and tok1 != tok2 and w2.hostname == "h2"

        # Runtime identity mismatch on register
        from studio_api.services import plans as plans_service

        monkeypatch.setattr(plans_service, "get_adapter_identity", lambda: {"image": "cli:v1", "image_id": "sha256:1"})
        with pytest.raises(ApiError) as err:
            worker_service.register_worker(
                session, name="w-bad", hostname="h", capabilities={}, bootstrap_token=cfg.worker_token, config=cfg
            )
        assert err.value.code == "WORKER_RUNTIME_MISMATCH"
        monkeypatch.undo()

        # Claim marks offline worker ONLINE and returns None when queue empty
        w.status = "OFFLINE"
        assert worker_service.claim(session, worker=w, config=cfg) is None
        assert w.status == "ONLINE"

        # Queued run with active attempt -> RECONCILIATION_REQUIRED
        run1 = _make_run_row(session, project_id, name="r-active", state="QUEUED")
        active_att = Attempt(run_id=run1.id, attempt_no=1, action="start", state="RUNNING", worker_id=w.id, compiled={})
        session.add(active_att)
        session.flush()
        assert worker_service.claim(session, worker=w, config=cfg) is None
        assert run1.state == "RECONCILIATION_REQUIRED"

        # Heartbeat unknown attempt -> 404; closed attempt -> 409
        with pytest.raises(ApiError) as err:
            worker_service.heartbeat(session, worker=w, attempt_id="missing", payload={})
        assert err.value.code == "ATTEMPT_NOT_FOUND"

        closed_att = Attempt(run_id=run1.id, attempt_no=2, action="start", state="EXITED", worker_id=w.id, compiled={})
        session.add(closed_att)
        session.flush()
        with pytest.raises(ApiError) as err:
            worker_service.heartbeat(session, worker=w, attempt_id=closed_att.id, payload={})
        assert err.value.code == "ATTEMPT_CLOSED"

        # Reattach flow: reconcile_stale marks active_att stale, then heartbeat with fencing token reattaches it!
        run1.state = "RUNNING"
        active_att.state = "RUNNING"
        active_att.fencing_token = "fence-123"
        active_att.heartbeat_at = datetime.now(timezone.utc) - timedelta(seconds=cfg.run_stale_seconds + 60)
        session.delete(closed_att)
        session.flush()

        marked = worker_service.reconcile_stale(session, cfg)
        assert run1.id in marked
        assert active_att.state == "RECONCILIATION_REQUIRED"

        # Wrong fencing token fails to reattach -> 409 ATTEMPT_CLOSED
        with pytest.raises(ApiError) as err:
            worker_service.heartbeat(session, worker=w, attempt_id=active_att.id, payload={"fencing_token": "wrong"})
        assert err.value.code == "ATTEMPT_CLOSED"

        # Matching fencing token reattaches and stores telemetry
        hb = worker_service.heartbeat(
            session,
            worker=w,
            attempt_id=active_att.id,
            payload={
                "fencing_token": "fence-123",
                "telemetry": {
                    "cpu_percent": 50.0,
                    "rss_bytes": 1024,
                    "gpu_metrics_available": False,
                    "process_metrics_available": True,
                },
            },
        )
        assert hb["state"] == "RUNNING"
        assert active_att.state == "RUNNING"
        assert active_att.supervisor["telemetry"]["cpu_percent"] == 50.0

        # complete with killed=True and non-user stop_reason -> RECONCILIATION_REQUIRED + failure diagnosis
        run_dirs = run_directories(run1.id)
        stderr_path = run_dirs["logs"] / "stderr.log"
        stderr_path.write_text("Worker shutting down\n")
        active_att.log_stderr = str(stderr_path)
        active_att.compiled = {"output_path": str(run_dirs["cli_output"])}
        session.flush()

        res = worker_service.complete(
            session,
            worker=w,
            attempt_id=active_att.id,
            exit_code=-9,
            payload={"killed": True, "stop_reason": "worker_shutdown"},
            config=cfg,
        )
        assert res["run_state"] == "RECONCILIATION_REQUIRED"
        assert active_att.supervisor["stop_reason"] == "worker_shutdown"
        assert active_att.observation["failure"]["source"] == "stderr"

        # Idempotent re-complete returns idempotent=True
        idem = worker_service.complete(
            session, worker=w, attempt_id=active_att.id, exit_code=-9, payload={}, config=cfg
        )
        assert idem["idempotent"] is True

        # attempt_status found & not found
        st = worker_service.attempt_status(session, worker=w, attempt_id=active_att.id)
        assert st["attempt_id"] == active_att.id
        with pytest.raises(ApiError) as err:
            worker_service.attempt_status(session, worker=w, attempt_id="nope")
        assert err.value.code == "ATTEMPT_NOT_FOUND"

        # Queued run with resume_payload on operation without resume contract -> BLOCKED
        run_no_resume = _make_run_row(
            session,
            project_id,
            name="no-resume",
            operation_id="wf.demo",
            state="QUEUED",
            frozen_request={"__resume_parameters": {"x": 1}},
        )
        assert worker_service.claim(session, worker=w, config=cfg) is None
        assert run_no_resume.state == "BLOCKED"

        # Queued run whose new-output directory already has content -> BLOCKED
        run_dirty = _make_run_row(
            session,
            project_id,
            name="dirty-out",
            operation_id="wf.demo",
            state="QUEUED",
            frozen_request={"output": str(run_output_path("placeholder")), "device": "cpu"},
        )
        dirty_out = run_output_path(run_dirty.id)
        dirty_out.mkdir(parents=True, exist_ok=True)
        (dirty_out / "existing.txt").write_text("x")
        run_dirty.frozen_request = {"output": str(dirty_out), "device": "cpu"}
        session.flush()
        assert worker_service.claim(session, worker=w, config=cfg) is None
        assert run_dirty.state == "BLOCKED"


# ------------------------------------------------------------------ services/mesh_extraction.py


def test_mesh_extraction_validation_publishing_and_errors(client, project_id, tmp_path, monkeypatch):
    # metadata errors
    big = tmp_path / "big.json"
    big.write_text('{"a": 1}')
    with pytest.raises(ValueError, match="not bounded metadata"):
        mesh_extraction.metadata(big, limit=2)
    lst = tmp_path / "list.json"
    lst.write_text("[1, 2, 3]")
    with pytest.raises(ValueError, match="invalid metadata"):
        mesh_extraction.metadata(lst)

    # check_writer with active exclusive flock
    lock_file = tmp_path / ".writer.lock"
    lock_file.write_text("")
    with lock_file.open("r+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ApiError) as err:
            mesh_extraction.check_writer(tmp_path / "CHECKPOINT.json")
        assert err.value.code == "MESH_SOURCE_ACTIVE"
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    mesh_extraction.check_writer(tmp_path / "CHECKPOINT.json")

    # geometry validation branches
    for bad in (
        "not-dict",
        {"frame": "", "shape_zyx": [4, 4, 4]},
        {
            "frame": "f",
            "shape_zyx": [4, 4, 4],
            "origin_xyz": [0, 0, float("nan")],
            "spacing_xyz": [1, 1, 1],
            "voxel_um": 1,
            "sheet_step": 1,
        },
        {
            "frame": "f",
            "shape_zyx": [4, 4, 4],
            "origin_xyz": [0, 0, 0],
            "spacing_xyz": [1, -1, 1],
            "voxel_um": 1,
            "sheet_step": 1,
        },
        {
            "frame": "f",
            "shape_zyx": [4, 4, 4],
            "origin_xyz": [0, 0, 0],
            "spacing_xyz": [1, 1, 1],
            "voxel_um": 0,
            "sheet_step": 1,
        },
    ):
        with pytest.raises(ApiError):
            mesh_extraction.geometry(bad, [4, 4, 4])

    # observe_mesh branches
    obs = _obs(execution_state="EXITED", publication_state="NONE", publications=[])
    assert mesh_extraction.observe_mesh(obs, tmp_path / "no-status", 1).execution_state == "FAILED"
    st_dir = tmp_path / "stop_out"
    st_dir.mkdir()
    (st_dir / "STATUS.json").write_text(json.dumps({"status": "CHECKPOINTED_STOP"}))
    assert mesh_extraction.observe_mesh(obs, st_dir, 0).execution_state == "STOPPED"

    # compile_mesh with resume=True
    cmd = CompiledCommand(
        argv=[],
        env={},
        output_path="/tmp/out",
        writes=[],
        effective_parameters={},
        parameter_digest="d",
        stable_namespace="ns",
    )
    compiled = mesh_extraction.compile_mesh(cmd, {"config": "/tmp/cfg.json", "resume": True})
    assert "--resume" in compiled.argv

    with SessionLocal() as session:
        # resolve_source invalid formats & unsupported types
        for bad_id, code in (
            ("nocolon", "MESH_SOURCE_REQUIRED"),
            ("bogus:123", "MESH_SOURCE_UNSUPPORTED"),
            ("asset:missing", "MESH_SOURCE_NOT_FOUND"),
            ("run:missing", "MESH_SOURCE_NOT_FOUND"),
        ):
            with pytest.raises(ApiError) as err:
                mesh_extraction.resolve_source(session, project_id, bad_id)
            assert err.value.code == code

        # Unsupported resource kind
        _, mesh_rev = _make_resource_revision(session, project_id, name="m", kind="mesh")
        with pytest.raises(ApiError) as err:
            mesh_extraction.resolve_source(session, project_id, f"asset:{mesh_rev.id}")
        assert err.value.code == "MESH_SOURCE_UNSUPPORTED"

        # Non-field run & active run
        non_field_run = _make_run_row(
            session, project_id, name="nf", operation_id="wf.demo_classical", state="COMPLETED"
        )
        session.add(Attempt(run_id=non_field_run.id, attempt_no=1, action="start", state="EXITED", compiled={}))
        session.flush()
        with pytest.raises(ApiError) as err:
            mesh_extraction.resolve_source(session, project_id, f"run:{non_field_run.id}")
        assert err.value.code == "MESH_SOURCE_UNSUPPORTED"

        active_run = _make_run_row(session, project_id, name="act", operation_id="wf.run", state="RUNNING")
        with pytest.raises(ApiError) as err:
            mesh_extraction.resolve_source(session, project_id, f"run:{active_run.id}")
        assert err.value.code == "MESH_SOURCE_ACTIVE"

        # Bare .npy asset: field_range branches, prepare errors, declare_geometry errors, check_frozen
        npy_dir = managed_data_root(project_id) / "npy-unit"
        npy_dir.mkdir(parents=True, exist_ok=True)
        npy_file = npy_dir / "field.npy"
        np.save(npy_file, np.zeros((4, 4, 4), dtype=np.float32))
        npy_sha = hashlib.sha256(npy_file.read_bytes()).hexdigest()
        _, npy_rev = _make_resource_revision(
            session,
            project_id,
            name="bare-npy",
            kind="field_array",
            path=str(npy_file),
            sha=npy_sha,
            scientific_meta={"verification_scope": "FULL_FILE_SHA256", "inspection": {"shape": [4, 4, 4]}},
        )
        src_id = f"asset:{npy_rev.id}"

        # field_range science failure & None values
        monkeypatch.setattr(science, "call", lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("bad")))
        assert mesh_extraction.field_range(session, project_id, src_id)["available"] is False
        monkeypatch.setattr(science, "call", lambda *_a, **_kw: (None, None))
        assert mesh_extraction.field_range(session, project_id, src_id)["available"] is False
        monkeypatch.setattr(science, "call", lambda *_a, **_kw: (-1.0, 2.5))
        fr = mesh_extraction.field_range(session, project_id, src_id)
        assert fr["available"] is True and fr["phi_min"] == -1.0
        monkeypatch.undo()

        # prepare validation errors
        with pytest.raises(ApiError) as err:
            mesh_extraction.prepare(session, project_id, {"unknown_param": 1})
        assert err.value.code == "MESH_PARAMETERS_INVALID"

        with pytest.raises(ApiError) as err:
            mesh_extraction.prepare(
                session, project_id, {"source_id": src_id, "followups": {"flatten": False, "tifxyz": True}}
            )
        assert err.value.code == "MESH_FOLLOWUPS_INVALID"

        with pytest.raises(ApiError) as err:
            mesh_extraction.prepare(session, project_id, {"source_id": src_id, "levels": [1.0]})
        assert err.value.code == "MESH_DIAGNOSTIC_ACK_REQUIRED"

        valid_geom = {
            "frame": "ct:test",
            "voxel_um": 9.0,
            "origin_xyz": [0.0, 0.0, 0.0],
            "spacing_xyz": [9.0, 9.0, 9.0],
            "shape_zyx": [4, 4, 4],
            "sheet_step": 1.0,
        }
        with pytest.raises(ApiError) as err:
            mesh_extraction.prepare(
                session,
                project_id,
                {"source_id": src_id, "diagnostic_ack": True, "levels": [1.0, 1.0], "geometry": valid_geom},
            )
        assert err.value.code == "MESH_LEVELS_INVALID"

        with pytest.raises(ApiError) as err:
            mesh_extraction.prepare(
                session,
                project_id,
                {
                    "source_id": src_id,
                    "diagnostic_ack": True,
                    "levels": [1.0],
                    "geometry": valid_geom,
                    "support_policy": "observed",
                },
            )
        assert err.value.code == "MESH_SUPPORT_INVALID"

        with pytest.raises(ApiError) as err:
            mesh_extraction.prepare(
                session,
                project_id,
                {
                    "source_id": src_id,
                    "diagnostic_ack": True,
                    "levels": [1.0],
                    "geometry": valid_geom,
                    "execution": "bad",
                },
            )
        assert err.value.code == "MESH_BUDGET_INVALID"

        with pytest.raises(ApiError) as err:
            mesh_extraction.prepare(
                session,
                project_id,
                {
                    "source_id": src_id,
                    "diagnostic_ack": True,
                    "levels": [1.0],
                    "geometry": valid_geom,
                    "execution": {"tile": 9999},
                },
            )
        assert err.value.code == "MESH_BUDGET_INVALID"

        # declare_geometry errors & idempotency
        with pytest.raises(ApiError) as err:
            mesh_extraction.declare_geometry(session, project_id, "dev", src_id, "not-a-dict")
        assert err.value.code == "MESH_GEOMETRY_REQUIRED"

        with pytest.raises(ApiError) as err:
            mesh_extraction.declare_geometry(session, project_id, "dev", src_id, {**valid_geom, "extra": 1})
        assert err.value.code == "MESH_GEOMETRY_INVALID"

        with pytest.raises(ApiError) as err:
            mesh_extraction.declare_geometry(session, project_id, "dev", src_id, {**valid_geom, "shape_zyx": [9, 9, 9]})
        assert err.value.code == "MESH_GEOMETRY_INVALID"

        declared = mesh_extraction.declare_geometry(session, project_id, "dev", src_id, valid_geom)
        assert declared["geometry"] == valid_geom
        # Idempotent repeat
        assert (
            mesh_extraction.declare_geometry(session, project_id, "dev", src_id, valid_geom)["geometry"] == valid_geom
        )
        # Conflicting geometry -> 409 MESH_GEOMETRY_KNOWN
        with pytest.raises(ApiError) as err:
            mesh_extraction.declare_geometry(session, project_id, "dev", src_id, {**valid_geom, "voxel_um": 12.0})
        assert err.value.code == "MESH_GEOMETRY_KNOWN"

        # check_frozen detects change
        snap = mesh_extraction.resolve_source(session, project_id, src_id)
        snap["geometry"] = {**valid_geom, "voxel_um": 99.0}
        with pytest.raises(ApiError) as err:
            mesh_extraction.check_frozen(session, project_id, snap)
        assert err.value.code == "MESH_SOURCE_CHANGED"

        # register_stream error & oversized descriptor
        monkeypatch.setattr(science, "call", lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("bad stream")))
        with pytest.raises(ApiError) as err:
            mesh_extraction.register_stream(session, project_id, "dev", "https://example.org/x", "s")
        assert err.value.code == "MESH_STREAM_INVALID"

        monkeypatch.setattr(science, "call", lambda *_a, **_kw: {"blob": "x" * ((1 << 20) + 10)})
        with pytest.raises(ApiError) as err:
            mesh_extraction.register_stream(session, project_id, "dev", "https://example.org/x", "s")
        assert err.value.code == "MESH_STREAM_TOO_LARGE"
        monkeypatch.undo()

        # publish_mesh_assets & backfill edge cases
        mrun = _make_run_row(session, project_id, name="mesh-pub", operation_id="wf.prepared_mesh", state="COMPLETED")
        assert mesh_extraction.publish_mesh_assets(session, mrun) == 0  # no attempt
        mout = run_output_path(mrun.id)
        mout.mkdir(parents=True, exist_ok=True)
        session.add(
            Attempt(run_id=mrun.id, attempt_no=1, action="start", state="EXITED", compiled={"output_path": str(mout)})
        )
        session.flush()
        assert mesh_extraction.publish_mesh_assets(session, mrun) == 0  # no MESH.json
        (mout / "MESH.json").write_text(json.dumps({"status": "FAILED"}))
        assert mesh_extraction.publish_mesh_assets(session, mrun) == 0
        (mout / "level-0001.obj").write_text("v 0 0 0\n")
        os.symlink(mout / "level-0001.obj", mout / "level-0002.obj")
        (mout / "MESH.json").write_text(
            json.dumps(
                {
                    "status": "MESH_READY",
                    "levels": [
                        "bad",
                        {"id": 99},  # missing file
                        {"id": 2},  # symlink skipped
                        {"id": 1, "level": 0.5, "faces": 1, "vertices": 3},
                    ],
                }
            )
        )
        assert mesh_extraction.backfill(session, project_id=project_id) == 1
        assert mesh_extraction.backfill(session) == 0  # idempotent


# ------------------------------------------------------------------ services/mesh_viewer.py & flattening.py


def test_mesh_viewer_and_flattening_branches(client, project_id, tmp_path, monkeypatch):
    # mesh_viewer._read & candidates
    f = tmp_path / "m.obj"
    f.write_bytes(b"v 0 0 0\n")
    assert mesh_viewer._read(f) == b"v 0 0 0\n"
    with pytest.raises(ValueError, match="byte budget"):
        mesh_viewer._read(f, limit=2)

    assert mesh_viewer.candidates(tmp_path / "no-such-dir") == []
    mroot = tmp_path / "mroot"
    (mroot / "meshes").mkdir(parents=True)
    (mroot / "flat").mkdir()
    (mroot / "surfaces" / "s1").mkdir(parents=True)
    (mroot / "meshes" / "a.obj").write_text("v 0 0 0\n")
    (mroot / "flat" / "a-flat.obj").write_text("v 0 0 0\n")
    (mroot / "surfaces" / "s1" / "map.npz").write_bytes(b"x")
    (mroot / "surfaces" / "s1" / "LEVEL.json").write_text("{}")
    os.symlink(mroot / "meshes" / "a.obj", mroot / "meshes" / "sym.obj")
    found = mesh_viewer.candidates(mroot)
    assert len(found) == 2

    with SessionLocal() as session:
        run = _make_run_row(session, project_id, name="mv-run", operation_id="wf.prepared_mesh", state="COMPLETED")
        att = Attempt(
            run_id=run.id, attempt_no=1, action="start", state="EXITED", compiled={"output_path": "/etc/outside"}
        )
        session.add(att)
        session.flush()
        with pytest.raises(ApiError) as err:
            mesh_viewer.output_root(session, run)
        assert err.value.code == "MESH_OUTPUT_INVALID"

        # Valid output_root inside workspace + list_models with -flat.obj filter & error skip + component errors
        out = run_output_path(run.id)
        (out / "meshes").mkdir(parents=True, exist_ok=True)
        obj = out / "meshes" / "sheet.obj"
        obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
        att.compiled = {"output_path": str(out)}
        session.flush()

        # Describe with missing file in `files` list and unavailable 3d mode
        monkeypatch.setattr(
            science,
            "call",
            lambda name, **kw: {
                "format": "obj",
                "family": "obj",
                "files": [str(obj), str(out / "meshes" / "missing.mtl")],
                "error": "corrupt",
                "flat": False,
                "textured": False,
            },
        )
        models, more = mesh_viewer.list_models(session, run, limit=10, offset=0, mesh="meshes/sheet-flat.obj")
        assert not more and len(models) == 1 and models[0]["modes"]["3d"]["available"] is False

        with pytest.raises(ApiError) as err:
            mesh_viewer.component(session, run, models[0]["id"], "geometry")
        assert err.value.code == "MESH_DISPLAY_UNAVAILABLE"

        # Valid 3d mode + ranged=True returns ProductResponse
        monkeypatch.setattr(
            science,
            "call",
            lambda name, **kw: {
                "format": "obj",
                "family": "obj",
                "files": [str(obj)],
                "flat": False,
                "textured": False,
            },
        )
        resp = mesh_viewer.component(session, run, models[0]["id"], "geometry", ranged=True)
        assert isinstance(resp, storage.ProductResponse)
        resp.stream.close()

        # describe raising ValueError is skipped by list_models
        monkeypatch.setattr(science, "call", lambda *a, **kw: (_ for _ in ()).throw(ValueError("bad")))
        models_err, _ = mesh_viewer.list_models(session, run, limit=10, offset=0)
        assert models_err == []
        monkeypatch.undo()

        # Flattening service unit branches
        with pytest.raises(ApiError) as err:
            flattening.config({"frame": "", "origin_xyz": [0, 0], "voxel_um": -1})
        assert err.value.code == "MESH_GEOMETRY_REQUIRED"
        cfg_val = flattening.config({"frame": "f", "origin_xyz": [0, 0, 0], "voxel_um": 9.0})
        p1 = flattening.publish(cfg_val, tmp_path)
        p2 = flattening.publish(cfg_val, tmp_path)
        assert p1 == p2 and p1.is_file()

        for bad_opt in (
            "bad",
            {"solver": "native", "extra": 1},
            {"solver": "native", "scope": "patches"},
            {"solver": "x"},
        ):
            with pytest.raises(ApiError) as err:
                flattening.options(bad_opt)
            assert err.value.code == "FLATTEN_OPTIONS_INVALID"
        assert flattening.options({"solver": "lscm", "scope": "patches"}) == {"solver": "lscm", "scope": "patches"}

        # ct_source branches
        assert flattening.ct_source(session, run) is None
        field_run = _make_run_row(
            session,
            project_id,
            name="f-http",
            request={"parameters": {"source": "https://example.org/ct.zarr", "voxel_um": 7.91}},
        )
        run.request = {"parameters": {"source_id": f"run:{field_run.id}"}}
        assert flattening.ct_source(session, run) == ("https://example.org/ct.zarr", 7.91)
        field_run.request = {"parameters": {"source": "/local/path"}}
        assert flattening.ct_source(session, run) is None

        # flatten_mesh_run errors
        with pytest.raises(ApiError) as err:
            flattening.flatten_mesh_run(
                session, project_id, "missing", {}, actor="dev", settings=settings(), correlation_id=""
            )
        assert err.value.code == "RUN_NOT_FOUND"
        with pytest.raises(ApiError) as err:
            flattening.flatten_mesh_run(
                session, project_id, field_run.id, {}, actor="dev", settings=settings(), correlation_id=""
            )
        assert err.value.code == "FLATTEN_SOURCE_INVALID"
        run.state = "RUNNING"
        with pytest.raises(ApiError) as err:
            flattening.flatten_mesh_run(
                session, project_id, run.id, {}, actor="dev", settings=settings(), correlation_id=""
            )
        assert err.value.code == "MESH_NOT_READY"

        # schedule captures ApiError into attempt.supervisor["followups"]
        run.state = "COMPLETED"
        run.request = {"parameters": {"followups": {"flatten": False}}}
        assert flattening.schedule(session, run, att, settings=settings(), correlation_id="") is None
        run.request = {"parameters": {"followups": {"flatten": True}}}
        assert flattening.schedule(session, run, att, settings=settings(), correlation_id="") is None
        assert att.supervisor["followups"]["status"] == "failed"


# ------------------------------------------------------------------ field_continue, prepared_assets, lasagna_binding, coverage, admin, runs


def test_field_continue_prepared_assets_lasagna_coverage_admin_and_runs(client, project_id, tmp_path, monkeypatch):
    # field_continue
    with pytest.raises(ApiError) as err:
        field_continue.validate_additional(0)
    assert err.value.code == "INVALID_ADDITIONAL_SWEEPS"
    with pytest.raises(ApiError):
        field_continue.validate_additional(True)
    assert field_continue.validate_additional(10) == 10

    field_continue.probe.cache_clear()
    monkeypatch.setattr(science, "call", lambda *a, **kw: {"budget": 0})
    with pytest.raises(ValueError, match="Invalid effective sweep budget"):
        field_continue.probe("/usr/bin/python", "/tmp/r", "sha1", "sha2")
    field_continue.probe.cache_clear()
    monkeypatch.undo()

    with SessionLocal() as session:
        run = _make_run_row(
            session,
            project_id,
            name="fc-run",
            state="PAUSED",
            frozen_request={"bounded_preparation": True, "until": "render"},
        )
        out = run_output_path(run.id)
        (out / "field").mkdir(parents=True, exist_ok=True)
        from studio_api.services.monitoring import Metadata

        reader = Metadata(out)
        # wrong until
        av = field_continue.availability(session, run, reader, {"global_converged": False, "sweep_budget": 100})
        assert av["available"] is False and "field-only" in av["reason"]

        # existing FIELD.json blocks continuation
        run.frozen_request = {"bounded_preparation": True, "until": "field"}
        (out / "FIELD.json").write_text("{}")
        av = field_continue.availability(session, run, reader, {"global_converged": False, "sweep_budget": 100})
        assert av["available"] is False and "Published" in av["reason"]
        (out / "FIELD.json").unlink()

        # non-cuda device blocks continuation
        from studio_api.services import capabilities

        fake_caps = types.SimpleNamespace(python_executable="/usr/bin/python", cuda_available=True, mps_available=False)
        monkeypatch.setattr(capabilities, "build_capabilities", lambda _s: fake_caps)
        (out / "RUN.json").write_text(json.dumps({"config": {"device": "cpu"}}))
        (out / "field" / "CHECKPOINT.json").write_text(json.dumps({"sweeps": 100}))
        av = field_continue.availability(session, run, reader, {"global_converged": False, "sweep_budget": 100})
        assert av["available"] is False and "CUDA" in av["reason"]

        # budget mismatch blocks continuation
        (out / "RUN.json").write_text(json.dumps({"config": {"device": "cuda"}}))
        reader2 = Metadata(out)
        reader2.read("RUN.json")
        reader2.read("field/CHECKPOINT.json")
        field_continue.probe.cache_clear()
        monkeypatch.setattr(science, "call", lambda *a, **kw: {"budget": 200})
        av = field_continue.availability(session, run, reader2, {"global_converged": False, "sweep_budget": 100})
        assert av["available"] is False and "budget changed" in av["reason"]

        # compile_continuation changed sha -> 409, valid with offline -> --offline
        cmd = CompiledCommand(
            argv=[],
            env={},
            output_path=str(out),
            writes=[],
            effective_parameters={"offline": True},
            parameter_digest="d",
            stable_namespace="ns",
        )
        with pytest.raises(ApiError) as err:
            field_continue.compile_continuation(
                cmd,
                {"checkpoint_sha256": "bad", "run_sha256": "bad", "python": "py", "target": 250},
                out,
                {},
            )
        assert err.value.code == "FIELD_CHECKPOINT_CHANGED"

        receipt = {
            "checkpoint_sha256": reader2.sha256["field/CHECKPOINT.json"],
            "run_sha256": reader2.sha256["RUN.json"],
            "python": "/usr/bin/python",
            "target": 250,
        }
        cc = field_continue.compile_continuation(cmd, receipt, out, {"env": {"CUDA_VISIBLE_DEVICES": "0"}})
        assert "--offline" in cc.argv and cc.env["CUDA_VISIBLE_DEVICES"] == "0"
        monkeypatch.undo()

        # prepared_assets edge cases
        with pytest.raises(ApiError) as err:
            prepared_assets.storage_bytes({"bounded_gib": float("nan")})
        assert err.value.code == "INVALID_STORAGE_BUDGET"

        with pytest.raises(ApiError) as err:
            prepared_assets.validate_request({"field_spacing_um": 10, "roi": [0, 1, 0, 1, 0, 1]}, {"fibres": "r1"})
        assert err.value.code == "PREPARATION_INPUTS_REQUIRED"
        with pytest.raises(ApiError) as err:
            prepared_assets.validate_request({"sweeps": 10}, {"fibres": "r1", "lasagna_input": "r2"})
        assert err.value.code == "INVALID_PREPARATION_PARAMETERS"
        with pytest.raises(ApiError) as err:
            prepared_assets.validate_request({}, {"fibres": "r1", "lasagna_input": "r2"})
        assert err.value.code == "PREPARATION_GEOMETRY_REQUIRED"

        # validate_inventory error paths
        inv_dir = tmp_path / "inv"
        inv_dir.mkdir()
        (inv_dir / "PREPARED_ASSET.json").write_text(json.dumps({"schema": "wrong", "files": {}}))
        with pytest.raises(ApiError) as err:
            prepared_assets.validate_inventory(inv_dir)
        assert err.value.code == "PREPARATION_INCOMPLETE"

        req_files = {
            "PREPARED.json",
            "FIBRES.json",
            "source.sqlite",
            "products.sqlite",
            "coarse/COARSE.json",
            "fibres/fibres.sqlite",
        }
        (inv_dir / "PREPARED_ASSET.json").write_text(
            json.dumps(
                {
                    "schema": "winding-prepared-asset-v1",
                    "files": {**{k: "a" * 64 for k in req_files}, "../escape": "a" * 64},
                }
            )
        )
        with pytest.raises(ApiError) as err:
            prepared_assets.validate_inventory(inv_dir)
        assert err.value.code == "PREPARATION_INCOMPLETE"

        # prepared_assets.process branches: already completed, missing producer, active producer, failed producer
        done_res, _ = _make_resource_revision(session, project_id, name="done-pa", kind="prepared_asset")
        done_job = ImportJob(
            project_id=project_id,
            state="COMPLETED",
            source_kind="prepared_assets",
            source_path="",
            resource_id=done_res.id,
            request={},
            created_by="dev",
        )
        session.add(done_job)
        session.flush()
        assert prepared_assets.process(session, done_job, settings(), correlation_id="").id == done_res.id

        miss_job = ImportJob(
            project_id=project_id,
            state="PREPARING",
            source_kind="prepared_assets",
            source_path="",
            request={"producer_run_id": "nope"},
            created_by="dev",
        )
        session.add(miss_job)
        session.flush()
        with pytest.raises(ApiError) as err:
            prepared_assets.process(session, miss_job, settings(), correlation_id="")
        assert err.value.code == "PREPARATION_RUN_MISSING"

        fail_run = _make_run_row(session, project_id, name="pa-fail", state="FAILED")
        fail_job = ImportJob(
            project_id=project_id,
            state="PREPARING",
            source_kind="prepared_assets",
            source_path="",
            request={"producer_run_id": fail_run.id},
            created_by="dev",
        )
        session.add(fail_job)
        session.flush()
        assert prepared_assets.process(session, fail_job, settings(), correlation_id="") is None
        assert fail_job.state == "PREPARATION_BLOCKED"

        # lasagna_binding error paths
        with pytest.raises(ApiError) as err:
            lasagna_binding.selected_ct(session, project_id, {"stream_ct_revision_id": "r1", "stream_scroll": "S1"})
        assert err.value.code == "CT_SELECTION_CONFLICT"

        bad_man = tmp_path / "bad_las.json"
        bad_man.write_text(json.dumps({"version": 1}))
        with pytest.raises(ApiError) as err:
            lasagna_binding.materialize_local_binding(session, project_id, {}, bad_man, tmp_path / "dest1", settings())
        assert err.value.code == "LASAGNA_MANIFEST_REQUIRED"

        monkeypatch.setattr(lasagna_binding, "LASAGNA_METADATA_LIMIT", 2)
        with pytest.raises(ApiError) as err:
            lasagna_binding.materialize_local_binding(session, project_id, {}, bad_man, tmp_path / "dest2", settings())
        assert err.value.code == "RECEIPT_TOO_LARGE"
        monkeypatch.undo()

        # coverage.py edge cases
        assert "Cannot resolve" in coverage_service._coverage_error(RuntimeError("x"), "source")["message"]
        with pytest.raises(ValueError, match="bad"):
            coverage_service._require(False, "bad")
        assert coverage_service.contains_roi([], "bad") is False
        assert coverage_service.contains_roi([], [5, 2, 0, 1, 0, 1]) is False
        cov_unknown = coverage_service.input_coverage(session, project_id, {"fibres": "x"}, {})
        assert cov_unknown["status"] == "unknown" and cov_unknown["errors"][0]["code"] == "COVERAGE_UNKNOWN"

        # services/admin.py restore failure & success paths + archive/tool errors
        with pytest.raises(ApiError) as err:
            admin_service.create_runtime_profile(
                session,
                actor="dev",
                payload=RuntimeProfileCreate(name="rt-dup", kind="cpu"),
                correlation_id="",
            )
            admin_service.create_runtime_profile(
                session,
                actor="dev",
                payload=RuntimeProfileCreate(name="rt-dup", kind="cpu"),
                correlation_id="",
            )
        assert err.value.code == "RUNTIME_EXISTS"

        with pytest.raises(ValueError, match="CUDA profile requires CUDA"):
            RuntimeProfileCreate(name="bad-cuda", kind="cuda", cuda=False)

        with pytest.raises(ApiError) as err:
            admin_service.create_model_tool(
                session,
                actor="dev",
                payload=ModelToolCreate(name="mt", kind="model", version="1", path=str(tmp_path / "missing.bin")),
                correlation_id="",
            )
        assert err.value.code == "MODEL_TOOL_MISSING"

        tool_file = tmp_path / "tool.bin"
        tool_file.write_bytes(b"weights")
        with pytest.raises(ApiError) as err:
            admin_service.create_model_tool(
                session,
                actor="dev",
                payload=ModelToolCreate(name="mt", kind="model", version="1", path=str(tool_file), sha256="0" * 64),
                correlation_id="",
            )
        assert err.value.code == "MODEL_TOOL_HASH_MISMATCH"

        # Archive & restore job processing (invalid archive, missing archive, unsupported target, changed digest, valid backup)
        pub_dir = published_root(project_id)
        pub_dir.mkdir(parents=True, exist_ok=True)
        with pytest.raises(ApiError) as err:
            admin_service.create_archive(
                session,
                project_id=project_id,
                actor="dev",
                payload=ArchiveCreate(path=str(tool_file)),
                config=settings(),
                correlation_id="",
            )
        assert err.value.code == "ARCHIVE_PATH"

        arc_file = pub_dir / "backup.tar.gz"
        with tarfile.open(arc_file, "w:gz") as tf:
            info = tarfile.TarInfo("not-a-backup.txt")
            data = b"hello"
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        with pytest.raises(ApiError) as err:
            admin_service.create_archive(
                session,
                project_id=project_id,
                actor="dev",
                payload=ArchiveCreate(path=str(arc_file), sha256="0" * 64),
                config=settings(),
                correlation_id="",
            )
        assert err.value.code == "ARCHIVE_HASH_MISMATCH"

        arc = admin_service.create_archive(
            session,
            project_id=project_id,
            actor="dev",
            payload=ArchiveCreate(path=str(arc_file)),
            config=settings(),
            correlation_id="",
        )
        rjob = admin_service.create_restore_job(
            session, project_id=project_id, actor="dev", archive=arc, payload=RestoreCreate(), correlation_id=""
        )
        # Invalid backup tar -> FAILED
        admin_service.process_restore_job(session, rjob, settings())
        assert rjob.state == "FAILED"

        # Unsupported target_root -> FAILED
        rjob2 = RestoreJob(
            archive_id=arc.id, project_id=project_id, state="QUEUED", request={"target_root": "other"}, created_by="dev"
        )
        session.add(rjob2)
        session.flush()
        admin_service.process_restore_job(session, rjob2, settings())
        assert rjob2.state == "FAILED"

        # Missing archive -> FAILED (avoid FK violation by keeping job detached)
        rjob3 = RestoreJob(
            id="rj3",
            archive_id="missing-arc",
            project_id=project_id,
            state="QUEUED",
            request={"target_root": "scratch"},
            created_by="dev",
        )
        admin_service.process_restore_job(session, rjob3, settings())
        assert rjob3.state == "FAILED"

        # Digest changed -> FAILED
        arc_file.write_bytes(b"tampered")
        rjob4 = RestoreJob(
            archive_id=arc.id,
            project_id=project_id,
            state="QUEUED",
            request={"target_root": "scratch"},
            created_by="dev",
        )
        session.add(rjob4)
        session.flush()
        admin_service.process_restore_job(session, rjob4, settings())
        assert rjob4.state == "FAILED"

        # services/runs.py targeted unit branches
        with pytest.raises(ApiError) as err:
            runs_service.resume_device_check(run, "invalid", session)
        assert err.value.code == "INVALID_RESUME"
        run.frozen_request = {"device": "cpu", "bounded_preparation": True}
        runs_service.resume_device_check(run, "cpu", session)  # same device -> no-op
        with pytest.raises(ApiError) as err:
            runs_service.resume_device_check(run, "cuda", session)
        assert err.value.code == "RESUME_DEVICE_UNSUPPORTED"

        run.frozen_request = {"device": "cpu", "bounded_preparation": False, "output": str(out)}
        with pytest.raises(ApiError) as err:
            runs_service.resume_device_check(run, "cuda", session)
        assert err.value.code == "RESUME_DEVICE_AFTER_FIELD"

        empty_out = tmp_path / "empty_out"
        empty_out.mkdir()
        run.frozen_request = {"device": "cpu", "bounded_preparation": False, "output": str(empty_out)}
        with pytest.raises(ApiError) as err:
            runs_service.resume_device_check(run, "cuda", session)
        assert err.value.code == "RESUME_DEVICE_TOO_EARLY"

        with pytest.raises(ApiError) as err:
            runs_service.resume_parameter_overrides(run, {"parameters": "not-dict"}, session)
        assert err.value.code == "INVALID_RESUME"

        with pytest.raises(ApiError) as err:
            runs_service.resume_route(_make_run_row(session, project_id, name="no-res-route", operation_id="wf.demo"))
        assert err.value.code == "RESUME_UNSUPPORTED"

        # allowed_actions_for across roles & states
        assert runs_service.allowed_actions_for("viewer", run) == []
        run.state = "RECONCILIATION_REQUIRED"
        assert "mark_terminated" in runs_service.allowed_actions_for("operator", run)
        run.state = "RUNNING"
        run.stop_requested = True
        assert "force_kill" in runs_service.allowed_actions_for("operator", run)

        # read_log edge cases: bad cursor, invalid stream, partial UTF-8 boundary
        with pytest.raises(ApiError) as err:
            runs_service.read_log(run, "stdout", 0, cursor="abc")
        assert err.value.code == "INVALID_CURSOR"
        with pytest.raises(ApiError) as err:
            runs_service.read_log(run, "both", 0, cursor="!!!not-b64!!!")
        assert err.value.code == "INVALID_CURSOR"
        with pytest.raises(ApiError) as err:
            runs_service.read_log(run, "unknown_stream", 0)
        assert err.value.code == "INVALID_STREAM"

        log_dirs = run_directories(run.id)
        stdout_file = log_dirs["logs"] / "stdout.log"
        # Multi-byte UTF-8 char (4-byte emoji) split across page boundary + incomplete trailing byte
        stdout_file.write_bytes("héllo \xf0\x9f".encode("latin1"))
        run.state = "RUNNING"
        chunk_active = runs_service.read_log(run, "stdout", 0, limit=10)
        assert chunk_active["next_offset"] == 6  # holds back incomplete 2-byte prefix of 4-byte UTF-8
        run.state = "COMPLETED"
        chunk_done = runs_service.read_log(run, "stdout", 0, limit=10)
        assert chunk_done["next_offset"] == 8  # finalizes with replacement char
        # Tail slicing mid multi-byte UTF-8 char backs up cleanly
        stdout_file.write_bytes("aaa€bbb".encode("utf-8"))
        tailed = runs_service.read_log(run, "stdout", 0, limit=4, tail=True)
        assert tailed["data"] == "€bbb"

        # Experiment unfrozen evaluation check
        exp = experiments_service.create_experiment(
            session,
            project_id=project_id,
            actor="dev",
            payload=ExperimentCreate(name="e-unfrozen", recipe_id="ct.demo.classical"),
            config=settings(),
            correlation_id="",
        )
        exp.evaluation = {"frozen": False}
        session.flush()
        from studio_api.models import ExperimentTrial

        trial = session.query(ExperimentTrial).filter_by(experiment_id=exp.id).one()
        with pytest.raises(ApiError) as err:
            experiments_service.add_evaluation(
                session, project_id=project_id, actor="dev", trial_id=trial.id, method="m", result={}, correlation_id=""
            )
        assert err.value.code == "EVALUATION_NOT_FROZEN"
        with pytest.raises(ApiError) as err:
            experiments_service.add_evaluation(
                session,
                project_id=project_id,
                actor="dev",
                trial_id="missing",
                method="m",
                result={},
                correlation_id="",
            )
        assert err.value.code == "TRIAL_NOT_FOUND"
