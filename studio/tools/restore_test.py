"""Restore a Studio backup in isolation and prove its contents are intact."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _safe_extract(archive: tarfile.TarFile, destination: Path) -> None:
    destination = destination.resolve()
    for member in archive.getmembers():
        target = (destination / member.name).resolve()
        if not target.is_relative_to(destination):
            raise SystemExit(f"refusing path traversal in archive: {member.name}")
        if member.issym() or member.islnk():
            raise SystemExit(f"refusing links in backup archive: {member.name}")
    archive.extractall(destination, filter="data")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", help="backup .tar.gz (default: newest in backups/)")
    args = parser.parse_args(argv)

    if args.archive:
        archive_path = Path(args.archive).expanduser().resolve()
    else:
        candidates = sorted((ROOT / "backups").glob("studio-*.tar.gz"))
        if not candidates:
            raise SystemExit("no backup archives found; run `make backup` first")
        archive_path = candidates[-1]

    with tempfile.TemporaryDirectory(prefix="studio-restore-") as temporary:
        restored = Path(temporary)
        with tarfile.open(archive_path, "r:gz") as archive:
            _safe_extract(archive, restored)

        manifest_path = restored / "manifest.json"
        if not manifest_path.is_file():
            raise SystemExit("backup is missing manifest.json")
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("format") != "winding-field-studio-backup/1":
            raise SystemExit(f"unsupported backup format: {manifest.get('format')}")

        missing = 0
        corrupted = 0
        verified = 0
        for item in manifest["files"]:
            path = restored / "payload" / item["path"]
            if not path.is_file():
                missing += 1
                continue
            if path.stat().st_size != item["bytes"] or _sha256(path) != item["sha256"]:
                corrupted += 1
                continue
            verified += 1

        database = manifest["database"]
        database_path = restored / "database" / database["file"]
        if not database_path.is_file() or _sha256(database_path) != database["sha256"]:
            raise SystemExit("database dump is missing or its digest differs")

        integrity = "not-applicable"
        if database["kind"] == "sqlite":
            connection = sqlite3.connect(database_path)
            try:
                integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
                tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                required = {"projects", "runs", "resources", "resource_revisions", "audit_events"}
                absent = sorted(required - tables)
                if absent:
                    raise SystemExit(f"restored database is missing tables: {absent}")
            finally:
                connection.close()
            if integrity != "ok":
                raise SystemExit(f"sqlite integrity check failed: {integrity}")

        print(f"archive:   {archive_path}")
        print(f"payload:   {verified} verified, {missing} missing, {corrupted} corrupted")
        print(f"database:  {database['kind']} ({database['bytes']} bytes)")
        print(f"integrity: {integrity}")
        if missing or corrupted:
            print("restore-test: FAIL")
            return 1
        print("restore-test: PASS")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
