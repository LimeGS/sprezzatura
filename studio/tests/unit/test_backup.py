"""Backups snapshot SQLite consistently and leave live sidecars out of the payload."""

from __future__ import annotations

import json
import sqlite3
import tarfile
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"


def _load(name: str):
    spec = spec_from_file_location(name, TOOLS / f"{name}.py")
    module = module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_backup_snapshots_sqlite_and_excludes_wal_sidecars(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    database = data / "studio.db"
    connection = sqlite3.connect(database)
    try:
        for table in ("projects", "runs", "resources", "resource_revisions", "audit_events"):
            connection.execute(f"CREATE TABLE {table} (id TEXT)")
        connection.commit()
    finally:
        connection.close()
    (data / "studio.db-wal").write_bytes(b"live wal")
    (data / "studio.db-shm").write_bytes(b"live shm")
    (data / "receipt.json").write_text("{}")
    for name in ("dev", "cache"):
        for root in (data, data / "managed-data"):
            (root / name).mkdir(parents=True)
            (root / name / "ct.npy").write_bytes(b"scan")

    archive = tmp_path / "backup.tar.gz"
    backup = _load("backup")
    assert (
        backup.main(
            [
                "--output",
                str(archive),
                "--data-root",
                str(data),
                "--database-url",
                f"sqlite:///{database}",
            ]
        )
        == 0
    )

    with tarfile.open(archive) as tar:
        manifest = json.load(tar.extractfile("manifest.json"))
        names = set(tar.getnames())
    assert {item["path"] for item in manifest["files"]} == {
        "receipt.json",
        "managed-data/dev/ct.npy",
        "managed-data/cache/ct.npy",
    }
    assert "database/studio.sqlite" in names
    assert "payload/studio.db-wal" not in names
    assert "payload/studio.db-shm" not in names

    restore = _load("restore_test")
    assert restore.main([str(archive)]) == 0

    original = archive.read_bytes()
    for output in (archive, data / "nested.tar.gz"):
        with pytest.raises((SystemExit, FileExistsError)):
            backup.main(["--output", str(output), "--data-root", str(data), "--database-url", f"sqlite:///{database}"])
    assert archive.read_bytes() == original
    assert not (data / "nested.tar.gz").exists()


def test_failed_backup_never_publishes(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    database = data / "studio.db"
    sqlite3.connect(database).close()
    output = tmp_path / "copy.tar.gz"
    backup = _load("backup")

    def fail(stream):
        raise OSError("interrupted verification")

    monkeypatch.setattr(backup, "verify_backup", fail)
    with pytest.raises(OSError, match="interrupted verification"):
        backup.main(["--output", str(output), "--data-root", str(data), "--database-url", f"sqlite:///{database}"])
    assert list(tmp_path.iterdir()) == [data]
