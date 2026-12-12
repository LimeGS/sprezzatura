import hashlib
import io
import tarfile
from types import SimpleNamespace

from studio_api.services.admin import process_restore_job, restore_dict
from studio_api.settings import settings


def test_restore_reports_members_and_manifest_checks(tmp_path):
    data = b"restored payload"
    source = tmp_path / "archive.tar"
    with tarfile.open(source, "w") as archive:
        item = tarfile.TarInfo("payload")
        item.size = len(data)
        archive.addfile(item, io.BytesIO(data))
    record = SimpleNamespace(path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    job = SimpleNamespace(
        id="restore-test",
        project_id="project",
        archive_id="archive",
        state="QUEUED",
        result={},
        request={},
        created_by="test",
        created_at=__import__("datetime").datetime.now(),
        updated_at=__import__("datetime").datetime.now(),
    )
    session = SimpleNamespace(get=lambda *args: record, flush=lambda: None)
    process_restore_job(session, job, settings())
    result = restore_dict(job)
    assert job.state == "COMPLETED"
    assert result["progress"]["status"] == "exited"
    assert result["progress"]["phase"] == "Checking restored manifest"


def test_restore_failure_is_not_successful_progress(tmp_path):
    source = tmp_path / "archive.tar"
    source.write_bytes(b"invalid tar")
    record = SimpleNamespace(path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    job = SimpleNamespace(id="restore-fail", project_id="project", archive_id="archive", state="QUEUED")
    session = SimpleNamespace(get=lambda *args: record, flush=lambda: None)
    process_restore_job(session, job, settings())
    from studio_api.services.job_progress import read_progress

    assert job.state == "FAILED"
    assert read_progress("project", "restores", job.id)["status"] == "failed"


def test_archive_registration_exposes_measured_hash_bytes(client, project_id):
    from studio_api.services.admin import create_archive
    from studio_api.services.job_progress import read_progress

    source = settings().data_root / "archive-progress.tar"
    source.write_bytes(b"archive payload")
    from studio_api.db import SessionLocal

    with SessionLocal() as session:
        record = create_archive(
            session,
            project_id=project_id,
            actor="test",
            payload=SimpleNamespace(path=str(source), sha256=None),
            config=settings(),
            correlation_id="test",
        )
        progress = read_progress(project_id, "archives", record.id)
    assert record.sha256 == hashlib.sha256(source.read_bytes()).hexdigest()
    assert progress["status"] == "exited" and progress["completed"] == progress["total"] == source.stat().st_size
