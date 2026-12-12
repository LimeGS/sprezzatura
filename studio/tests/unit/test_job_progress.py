import hashlib

from studio_api.storage import file_sha256


def test_job_hash_progress_is_visible_outside_database_transaction(tmp_path):
    from studio_api.services.job_progress import observe, read_progress

    path = tmp_path / "payload"
    path.write_bytes(b"x" * (2 << 20))
    with observe("project", "imports", "job", "Inspecting imported data"):
        sha, size = file_sha256(path, chunk=1 << 19)
        assert sha == hashlib.sha256(path.read_bytes()).hexdigest()
        assert size == 2 << 20
        live = read_progress("project", "imports", "job")
        assert live["status"] == "running"
    final = read_progress("project", "imports", "job")
    assert final["status"] == "exited" and final["attempt_id"] == "imports:job"


def test_copy_reports_bytes_and_keeps_verified_payload(tmp_path):
    from studio_api.services.job_progress import observe, read_progress
    from studio_api.services.resources import _copy_file_safe

    source = tmp_path / "source"
    source.write_bytes(b"payload" * (1 << 18))
    target = tmp_path / "target"
    with observe("project", "imports", "copy", "Importing"):
        sha, size, _ = _copy_file_safe(source, target, max_bytes=source.stat().st_size)
    progress = read_progress("project", "imports", "copy")
    assert target.read_bytes() == source.read_bytes()
    assert sha == hashlib.sha256(source.read_bytes()).hexdigest()
    assert progress["unit"] == "bytes" and progress["completed"] == size == progress["total"]


def test_copy_rejects_growth_before_writing_beyond_budget(tmp_path):
    import pytest
    from studio_api.errors import ApiError
    from studio_api.services.resources import _copy_file_safe

    source = tmp_path / "source"
    source.write_bytes(b"x" * 100)
    target = tmp_path / "target"
    with pytest.raises(ApiError):
        _copy_file_safe(source, target, max_bytes=50)
    assert not target.exists()
    assert list(tmp_path.iterdir()) == [source]


def test_small_hashes_do_not_force_a_sidecar_write_per_file(tmp_path, monkeypatch):
    from studio_api.services import job_progress as progress

    writes = []
    replace = progress.os.replace

    def saved(*args):
        writes.append(1)
        return replace(*args)

    monkeypatch.setattr(progress.os, "replace", saved)
    path = tmp_path / "payload"
    path.write_bytes(b"x")
    with progress.observe("project", "imports", "many", "Hashing tree"):
        for _ in range(100):
            file_sha256(path)
    assert len(writes) <= 3


def test_unsafe_optional_sidecar_directory_cannot_break_jobs_or_reads(tmp_path):
    from studio_api.services.job_progress import observe, read_progress
    from studio_api.settings import settings

    root = settings().data_root / "job-progress" / "unsafe-project"
    root.parent.mkdir(parents=True, exist_ok=True)
    root.symlink_to(tmp_path, target_is_directory=True)
    with observe("unsafe-project", "imports", "job", "Importing"):
        pass
    assert read_progress("unsafe-project", "imports", "job") is None
