"""Restore a Studio backup in isolation and prove its contents are intact."""

from __future__ import annotations

import argparse
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages/contracts"))
from studio_contracts.backup import verify_backup  # noqa: E402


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
        with archive_path.open("rb") as stream:
            manifest, _ = verify_backup(stream, restored)
        database = manifest["database"]
        database_path = restored / "database" / database["file"]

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
        print(f"payload:   {len(manifest['files'])} verified, 0 missing, 0 corrupted")
        print(f"database:  {database['kind']} ({database['bytes']} bytes)")
        print(f"integrity: {integrity}")
        print("restore-test: PASS")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
