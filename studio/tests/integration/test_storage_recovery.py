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
