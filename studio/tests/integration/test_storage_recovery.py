import hashlib
import io
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from studio_api.db import SessionLocal
from studio_api.models import UploadSession
from studio_api.services import resources
from studio_api.services.paths import published_root
from studio_api.settings import settings
from studio_scheduler.main import process_imports, process_restores
from test_resources_flow import npy_bytes, upload_bytes


def test_retry_rolled_back_key(project_id):
    from studio_api.services.idempotency import begin

    with SessionLocal() as session:
        begin(session, project_id, "retry", "a" * 64)
        session.rollback()
        assert begin(session, project_id, "retry", "a" * 64)


def test_upload_limits(client, headers, project_id, monkeypatch):
    url = f"/v1/projects/{project_id}/uploads"
    body = {"filename": "ct.npy", "expected_bytes": 9 << 20}
    monkeypatch.setattr(settings(), "max_upload_bytes", 8 << 20)
    assert client.post(url, headers=headers, json=body).status_code == 413
    monkeypatch.setattr(settings(), "max_upload_bytes", 10 << 20)
    uid = client.post(url, headers=headers, json=body).json()["id"]
    response = client.put(f"{url}/{uid}/chunks", headers={**headers, "X-Upload-Offset": "0"}, content=b"x" * (9 << 20))
    assert response.status_code == 413


def test_changed_upload(client, headers, project_id):
    data = npy_bytes(np.ones((2, 2, 2), dtype="u1"))
    upload = upload_bytes(client, headers, project_id, "ct.npy", data)
    with SessionLocal() as session:
        path = Path(session.get(UploadSession, upload["id"]).partial_path)
    path.write_bytes(data[:-1] + b"\0")
    body = {"name": "ct", "mode": "upload", "upload_id": upload["id"]}
    assert client.post(f"/v1/projects/{project_id}/imports", json=body, headers=headers).status_code == 202
    assert process_imports(settings()) == 0
    assert path.exists()


def test_upload_hash_allows_unrelated_sqlite_writer(client, headers, project_id, monkeypatch):
    import sqlite3

    from sqlalchemy.engine import make_url

    url = make_url(settings().database_url)
    if url.get_backend_name() != "sqlite":
        pytest.skip("SQLite writer lock")
    original = resources.payload_sha
    checks = []

    def hash_with_writer(*args, **kwargs):
        with sqlite3.connect(url.database, timeout=0.1) as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.rollback()
        checks.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(resources, "payload_sha", hash_with_writer)
    upload_bytes(client, headers, project_id, "ct.npy", b"sample")
    assert checks


def test_retry_after_uncommitted_chunk(client, headers, project_id):
    base = f"/v1/projects/{project_id}/uploads"
    upload = client.post(base, headers=headers, json={"filename": "ct.npy", "expected_bytes": 3}).json()
    url = f"{base}/{upload['id']}"
    with SessionLocal() as session:
        path = Path(session.get(UploadSession, upload["id"]).partial_path)
    path.write_bytes(b"old")

    def send(_):
        return client.put(url + "/chunks", headers={**headers, "X-Upload-Offset": "0"}, content=b"new").status_code

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(send, range(2))) == [200, 409]
    assert path.read_bytes() == b"new"
    assert client.post(url + "/complete", headers=headers).status_code == 200


@pytest.mark.parametrize("failure", ["_record_revision", "_sync_managed_parents"])
def test_import_rollback_preserves_upload(client, headers, project_id, monkeypatch, failure):
    data = npy_bytes(np.ones((2, 2, 2), dtype="u1"))
    upload = upload_bytes(client, headers, project_id, "ct.npy", data)
    with SessionLocal() as session:
        path = Path(session.get(UploadSession, upload["id"]).partial_path)
    url = f"/v1/projects/{project_id}/imports"
    body = {"name": "ct", "mode": "upload", "upload_id": upload["id"]}
    assert client.post(url, json=body, headers=headers).status_code == 202
    assert client.post(url, json=body, headers=headers).status_code == 409

    def fail(*args, **kwargs):
        raise RuntimeError("interrupted revision")

    with monkeypatch.context() as patch:
        patch.setattr(resources, failure, fail)
        assert process_imports(settings()) == 0
    assert path.read_bytes() == data
    assert not list(resources.managed_data_root(project_id).rglob("ct.npy"))
    assert client.post(url, json=body, headers=headers).status_code == 202
    assert process_imports(settings()) == 1
    assert not path.exists()
    assert client.post(url, json=body, headers=headers).status_code == 409


def test_archive_project_boundary(client, headers, project_id):
    path = published_root("other") / "copy.tar"
    path.write_bytes(b"private")
    url = f"/v1/projects/{project_id}/archives"
    assert client.post(url, json={"path": str(path)}, headers=headers).status_code == 422


def snapshot(path, case):
    def add(name, data):
        member = tarfile.TarInfo(name)
        member.size = len(data)
        archive.addfile(member, io.BytesIO(data))

    sha = hashlib.sha256(b"x").hexdigest()
    files = [{"path": str(i), "bytes": 1, "sha256": sha} for i in range(501 if case == "late" else 1)]
    db = {"kind": "postgresql", "file": "studio.sql", "bytes": 1, "sha256": sha}
    manifest = {"format": "winding-field-studio-backup/1", "database": db, "files": files}
    with tarfile.open(path, "w:gz") as archive:
        if case == "pax":
            header = tarfile.TarInfo("metadata")
            header.type = tarfile.XHDTYPE
            header.size = 2**32
            archive.fileobj.write(header.tobuf())
            return
        if case == "legacy":
            add("MANIFEST.json", b"{")
        elif case == "invalid":
            add("manifest.json", b"{")
        elif case != "missing":
            add("manifest.json", json.dumps(manifest).encode())
        if case == "unsafe":
            add("../escape", b"x")
        add("database/studio.sql", b"z" if case == "database" else b"x")
        for entry in files:
            add("payload/" + entry["path"], b"z" if entry["path"] == "500" else b"x")


@pytest.mark.parametrize(
    "case", ["missing", "late", "database", "legacy", "invalid", "unsafe", "limit", "pax", "valid"]
)
def test_restore(client, headers, project_id, monkeypatch, case):
    base = f"/v1/projects/{project_id}"
    path = published_root(project_id) / "backup.tar.gz"
    snapshot(path, case)
    if case == "limit":
        with tarfile.open(path) as archive:
            monkeypatch.setattr(settings(), "max_import_bytes", sum(m.size for m in archive) - 1)
    archive = client.post(base + "/archives", headers=headers, json={"path": str(path)}).json()
    route = f"{base}/archives/{archive['id']}/restore"
    assert client.post(route, headers=headers, json={"target_root": "/tmp"}).status_code == 422
    job = client.post(route, headers=headers, json={"target_root": "scratch"}).json()
    assert job["target"] == f"scratch/restore/{job['id']}"
    assert process_restores() == 1
    result = client.get(f"{base}/restores/{job['id']}", headers=headers).json()
    assert result["state"] == ("COMPLETED" if case == "valid" else "FAILED"), result
    target = settings().data_root / "scratch" / "restore" / job["id"]
    assert target.exists() == (case == "valid")
    if case == "valid":
        assert (target / "payload/0").read_bytes() == b"x"
        assert (target / "database/studio.sql").read_bytes() == b"x"
        assert result["result"]["target"] == str(target)
        assert result["result"]["manifest_verified"] is True
    assert not (target.parent / "escape").exists()
    assert process_restores() == 0


def test_restore_rejects_redirected_scratch_directory(client, headers, project_id, tmp_path):
    base = f"/v1/projects/{project_id}"
    path = published_root(project_id) / "backup.tar.gz"
    snapshot(path, "valid")
    archive = client.post(base + "/archives", headers=headers, json={"path": str(path)}).json()
    job = client.post(f"{base}/archives/{archive['id']}/restore", headers=headers, json={}).json()
    (settings().data_root / "scratch" / "restore").symlink_to(tmp_path, target_is_directory=True)
    assert process_restores() == 1
    result = client.get(f"{base}/restores/{job['id']}", headers=headers).json()
    assert result["state"] == "FAILED" and not (tmp_path / job["id"]).exists()


@pytest.mark.parametrize("first", ["invalid", "commit"])
def test_failed_restore_does_not_block_next_job(client, headers, project_id, first, monkeypatch):
    from sqlalchemy.orm import Session
    from studio_api.models import RestoreJob

    base = f"/v1/projects/{project_id}"
    jobs = []
    for case in (first, "valid"):
        path = published_root(project_id) / f"{case}.tar.gz"
        snapshot(path, case)
        archive = client.post(base + "/archives", headers=headers, json={"path": str(path)}).json()
        job = client.post(f"{base}/archives/{archive['id']}/restore", headers=headers, json={}).json()
        jobs.append(f"{base}/restores/{job['id']}")
    failed_target = settings().data_root / "scratch" / "restore" / jobs[0].split("/")[-1]
    if first == "commit":
        commit = Session.commit

        def interrupt(session):
            if any(isinstance(row, RestoreJob) and row.state == "COMPLETED" for row in session.dirty):
                assert failed_target.exists()
                monkeypatch.setattr(Session, "commit", commit)
                raise RuntimeError("commit failed")
            return commit(session)

        monkeypatch.setattr(Session, "commit", interrupt)
    assert process_restores() == 2
    results = [client.get(url, headers=headers).json() for url in jobs]
    assert [row["state"] for row in results] == ["FAILED", "COMPLETED"]
    assert [row["progress"]["status"] for row in results] == ["failed", "exited"]
    assert not failed_target.exists()


def test_retention_preview_constant_sql_queries_and_lifecycle_equivalence(client, headers, project_id):
    from datetime import datetime, timedelta, timezone

    from sqlalchemy import event
    from studio_api.models import Pin, Project, Resource, ResourceRevision, Run
    from studio_api.services import storage_admin
    from studio_api.services.paths import cache_root, published_root, run_output_path

    storage_admin.invalidate_tree_bytes_cache()
    old_ts = datetime.now(timezone.utc) - timedelta(days=30)
    recent_ts = datetime.now(timezone.utc) - timedelta(days=1)

    def seed_batch(session, target_pid, other_pid, *, expired_count: int, other_bundles: int, prefix: str):
        expired_ids = []
        for idx in range(expired_count):
            run = Run(
                project_id=target_pid,
                name=f"{prefix}-exp-{idx}",
                operation_id="wf.run",
                workspace_rel=f"workspaces/{prefix}-exp-{idx}",
                state="COMPLETED",
                created_by="dev",
                updated_at=old_ts,
            )
            session.add(run)
            session.flush()
            out = run_output_path(run.id)
            out.mkdir(parents=True, exist_ok=True)
            (out / "output.bin").write_bytes(b"e" * 128)
            res = Resource(project_id=target_pid, name=f"{prefix}-bundle-{idx}", kind="run_bundle", created_by="dev")
            session.add(res)
            session.flush()
            session.add(
                ResourceRevision(
                    resource_id=res.id,
                    revision_no=1,
                    content_sha256="a" * 64,
                    bytes=128,
                    scientific_meta={"run_id": run.id},
                    created_by="dev",
                )
            )
            expired_ids.append(run.id)
        for idx in range(other_bundles):
            res = Resource(project_id=other_pid, name=f"{prefix}-other-{idx}", kind="run_bundle", created_by="dev")
            session.add(res)
            session.flush()
            session.add(
                ResourceRevision(
                    resource_id=res.id,
                    revision_no=1,
                    content_sha256="b" * 64,
                    bytes=64,
                    scientific_meta={"run_id": f"other-run-{prefix}-{idx}"},
                    created_by="dev",
                )
            )
        return expired_ids

    with SessionLocal() as session:
        other = Project(slug="other-ret-bench", name="Other", created_by="dev")
        empty_pins_project = Project(slug="no-pins-proj", name="No Pins", created_by="dev")
        session.add_all([other, empty_pins_project])
        session.flush()

        active_run = Run(
            project_id=project_id,
            name="active-run",
            operation_id="wf.run",
            workspace_rel="workspaces/active-run",
            state="RUNNING",
            created_by="dev",
            updated_at=old_ts,
        )
        grace_run = Run(
            project_id=project_id,
            name="grace-run",
            operation_id="wf.run",
            workspace_rel="workspaces/grace-run",
            state="COMPLETED",
            created_by="dev",
            updated_at=recent_ts,
        )
        pinned_run = Run(
            project_id=project_id,
            name="pinned-run",
            operation_id="wf.run",
            workspace_rel="workspaces/pinned-run",
            state="COMPLETED",
            created_by="dev",
            updated_at=old_ts,
        )
        session.add_all([active_run, grace_run, pinned_run])
        session.flush()
        for run, size in ((active_run, 64), (grace_run, 96), (pinned_run, 112)):
            out = run_output_path(run.id)
            out.mkdir(parents=True, exist_ok=True)
            (out / "data.bin").write_bytes(b"d" * size)

        pinned_res = Resource(project_id=project_id, name="pinned-bundle", kind="run_bundle", created_by="dev")
        session.add(pinned_res)
        session.flush()
        pinned_rev = ResourceRevision(
            resource_id=pinned_res.id,
            revision_no=1,
            content_sha256="c" * 64,
            bytes=112,
            scientific_meta={"run_id": pinned_run.id},
            created_by="dev",
        )
        session.add(pinned_rev)
        session.flush()
        session.add(Pin(revision_id=pinned_rev.id, project_id=project_id, reason="keep", created_by="dev"))

        small_expired = seed_batch(session, project_id, other.id, expired_count=3, other_bundles=5, prefix="s")
        seed_batch(session, empty_pins_project.id, other.id, expired_count=4, other_bundles=0, prefix="np")
        (published_root(project_id) / "pub.bin").write_bytes(b"p" * 200)
        (cache_root() / "cached.bin").write_bytes(b"k" * 300)
        session.commit()
        other_id = other.id
        empty_pins_id = empty_pins_project.id
        active_id, grace_id, pinned_id = active_run.id, grace_run.id, pinned_run.id

    def count_preview_queries(pid: str, *, include_cache: bool = False):
        queries: list[str] = []

        def listener(conn, cursor, statement, parameters, context, executemany):
            queries.append(statement)

        with SessionLocal() as session:
            bind = session.get_bind()
            event.listen(bind, "before_cursor_execute", listener)
            try:
                result = storage_admin.retention_preview(
                    session, project_id=pid, grace_days=10, include_cache=include_cache
                )
            finally:
                event.remove(bind, "before_cursor_execute", listener)
        return len(queries), result

    # Project with zero pins skips the run_bundle query completely (only pins + runs)
    q_no_pins, _ = count_preview_queries(empty_pins_id)
    assert q_no_pins == 2

    # Small scale: 3 SQL queries (pins, pinned run_bundles, runs)
    q_small, prev_small = count_preview_queries(project_id)
    assert q_small == 3

    # Grow expired runs and cross-project run_bundles significantly; SQL query count stays constant
    with SessionLocal() as session:
        large_expired = seed_batch(session, project_id, other_id, expired_count=25, other_bundles=60, prefix="l")
        session.commit()
    all_expired = set(small_expired + large_expired)

    q_large, prev_large = count_preview_queries(project_id)
    assert q_large == q_small == 3

    protected_by_run = {item["run_id"]: item["reason"] for item in prev_large["protected"]}
    assert protected_by_run == {
        active_id: "active run",
        grace_id: "inside the retention grace window",
        pinned_id: "a published revision is pinned",
    }
    assert prev_large["active_runs"] == [active_id]
    candidate_ids = {item["run_id"] for item in prev_large["candidates"] if item["kind"] == "workspace"}
    assert candidate_ids == all_expired
    assert prev_large["candidate_bytes"] == len(all_expired) * 128

    # Apply via HTTP and verify freed bytes and post-apply usage/preview consistency
    apply_resp = client.post(
        f"/v1/projects/{project_id}/storage/retention/apply",
        headers=headers,
        json={"dry_run": False, "grace_days": 10, "include_cache": True},
    )
    assert apply_resp.status_code == 200
    applied = apply_resp.json()
    assert applied["dry_run"] is False
    assert applied["removed"] == len(all_expired) + 1
    assert applied["freed_bytes"] == len(all_expired) * 128 + 300

    usage_after = client.get(f"/v1/projects/{project_id}/storage/roots", headers=headers).json()["usage"]
    assert usage_after["workspace_bytes"] == 64 + 96 + 112
    assert usage_after["published_bytes"] == 200
    assert usage_after["pin_count"] == 1

    preview_after = client.post(
        f"/v1/projects/{project_id}/storage/retention/preview",
        headers=headers,
        json={"dry_run": True, "grace_days": 10, "include_cache": True},
    ).json()
    assert preview_after["candidates"] == []
    assert preview_after["candidate_bytes"] == 0


def test_retention_preview_include_cache_false_skips_cache_walk(client, headers, project_id, monkeypatch):
    import os

    from studio_api.services import storage_admin
    from studio_api.services.paths import cache_root

    storage_admin.invalidate_tree_bytes_cache()
    cache = cache_root()
    (cache / "blob.bin").write_bytes(b"c" * 512)

    walked: list[str] = []
    real_walk = os.walk

    def spy_walk(top, *args, **kwargs):
        walked.append(os.path.abspath(os.fspath(top)))
        return real_walk(top, *args, **kwargs)

    monkeypatch.setattr(os, "walk", spy_walk)

    resp_no_cache = client.post(
        f"/v1/projects/{project_id}/storage/retention/preview",
        headers=headers,
        json={"dry_run": True, "grace_days": 10, "include_cache": False},
    )
    assert resp_no_cache.status_code == 200
    assert all(item["kind"] != "cache" for item in resp_no_cache.json()["candidates"])
    assert os.path.abspath(cache) not in walked

    resp_with_cache = client.post(
        f"/v1/projects/{project_id}/storage/retention/preview",
        headers=headers,
        json={"dry_run": True, "grace_days": 10, "include_cache": True},
    )
    assert resp_with_cache.status_code == 200
    cache_items = [item for item in resp_with_cache.json()["candidates"] if item["kind"] == "cache"]
    assert len(cache_items) == 1 and cache_items[0]["bytes"] == 512
    assert os.path.abspath(cache) in walked


def test_project_usage_caches_terminal_and_published_but_bypasses_active_runs(client, headers, project_id, monkeypatch):
    import os
    from datetime import datetime, timedelta, timezone

    from studio_api.models import Run
    from studio_api.services import storage_admin
    from studio_api.services.paths import published_root, run_output_path

    storage_admin.invalidate_tree_bytes_cache()
    old_ts = datetime.now(timezone.utc) - timedelta(days=20)
    with SessionLocal() as session:
        active_run = Run(
            project_id=project_id,
            name="active-usage",
            operation_id="wf.run",
            workspace_rel="workspaces/active-usage",
            state="RUNNING",
            created_by="dev",
            updated_at=old_ts,
        )
        terminal_run = Run(
            project_id=project_id,
            name="terminal-usage",
            operation_id="wf.run",
            workspace_rel="workspaces/terminal-usage",
            state="COMPLETED",
            created_by="dev",
            updated_at=old_ts,
        )
        session.add_all([active_run, terminal_run])
        session.flush()
        active_out = run_output_path(active_run.id)
        terminal_out = run_output_path(terminal_run.id)
        active_out.mkdir(parents=True, exist_ok=True)
        terminal_out.mkdir(parents=True, exist_ok=True)
        (active_out / "live.bin").write_bytes(b"a" * 100)
        (terminal_out / "done.bin").write_bytes(b"t" * 250)
        pub = published_root(project_id)
        (pub / "pub1.bin").write_bytes(b"p" * 400)
        session.commit()

    walked: list[str] = []
    real_walk = os.walk

    def spy_walk(top, *args, **kwargs):
        walked.append(os.path.abspath(os.fspath(top)))
        return real_walk(top, *args, **kwargs)

    monkeypatch.setattr(os, "walk", spy_walk)

    # Cold request walks active workspace, terminal workspace, and published root
    u1 = client.get(f"/v1/projects/{project_id}/storage/roots", headers=headers).json()["usage"]
    assert u1["workspace_bytes"] == 350
    assert u1["published_bytes"] == 400
    assert os.path.abspath(active_out) in walked
    assert os.path.abspath(terminal_out) in walked
    assert os.path.abspath(pub) in walked

    # Warm request reuses cached terminal workspace and published root, but still walks active workspace
    walked.clear()
    u2 = client.get(f"/v1/projects/{project_id}/storage/roots", headers=headers).json()["usage"]
    assert u2 == u1
    assert walked == [os.path.abspath(active_out)]

    # Overwriting an existing file in place inside the active workspace reports fresh bytes immediately
    (active_out / "live.bin").write_bytes(b"a" * 600)
    u3 = client.get(f"/v1/projects/{project_id}/storage/roots", headers=headers).json()["usage"]
    assert u3["workspace_bytes"] == 850

    # Adding a published artifact invalidates the published_root cache via directory mtime_ns
    (pub / "pub2.bin").write_bytes(b"q" * 150)
    st = pub.stat()
    os.utime(pub, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    u4 = client.get(f"/v1/projects/{project_id}/storage/roots", headers=headers).json()["usage"]
    assert u4["published_bytes"] == 550
