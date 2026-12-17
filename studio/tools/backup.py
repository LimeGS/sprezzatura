"""Create a verifiable backup of the Studio database and managed payloads."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages/contracts"))
from studio_contracts.backup import verify_backup  # noqa: E402

SKIP_DIRS = {"cache", "dev"}


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sqlite_path(url: str) -> Path | None:
    prefix = "sqlite:///"
    if not url.startswith(prefix):
        return None
    raw = url[len(prefix) :]
    return Path(raw).expanduser().resolve()


def _dump_database(url: str, directory: Path) -> dict:
    sqlite_path = _sqlite_path(url)
    if sqlite_path is not None:
        if not sqlite_path.is_file():
            raise SystemExit(f"sqlite database not found: {sqlite_path}")
        target = directory / "studio.sqlite"
        source = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
        try:
            destination = sqlite3.connect(target)
            try:
                source.backup(destination)
            finally:
                destination.close()
        finally:
            source.close()
        return {"kind": "sqlite", "file": target.name, "sha256": _sha256(target), "bytes": target.stat().st_size}

    if url.startswith(("postgresql://", "postgresql+psycopg://")):
        # Compose uses a SQLAlchemy dialect. pg_dump expects a libpq URI.
        url = "postgresql://" + url.split("://", 1)[1]
        parsed = urlsplit(url)
        if "#" in url or url.count("@") != int("@" in parsed.netloc):
            raise SystemExit("percent-encode reserved characters in PostgreSQL credentials")
        env = os.environ.copy()
        env.pop("STUDIO_DATABASE_URL", None)
        if parsed.password is not None:
            env["PGPASSWORD"] = unquote(parsed.password, errors="strict")
            user, _, hosts = parsed.netloc.rpartition("@")
            url = parsed._replace(netloc=user.partition(":")[0] + "@" + hosts).geturl()
        # Keep the raw encoding and order of other libpq options.
        if parsed.query:
            options = []
            for option in parsed.query.split("&"):
                key, equals, value = option.partition("=")
                if unquote(key) == "sslpassword":
                    raise SystemExit("sslpassword is unsupported for command-line backups")
                if equals and unquote(key) == "password":
                    env["PGPASSWORD"] = unquote(value, errors="strict")
                else:
                    options.append(option)
            url = url.partition("?")[0] + ("?" + "&".join(options) if options else "")

        pg_dump = shutil.which("pg_dump")
        if pg_dump is None:
            raise SystemExit("pg_dump is required to back up a PostgreSQL Studio database")
        target = directory / "studio.sql"
        with target.open("wb") as stream:
            result = subprocess.run(
                [pg_dump, "--no-owner", "--no-privileges", "--format=plain", url],
                env=env,
                stdout=stream,
                stderr=subprocess.PIPE,
            )
        if result.returncode != 0:
            raise SystemExit(f"pg_dump failed with exit code {result.returncode}")
        if not target.stat().st_size:
            raise SystemExit("pg_dump produced an empty dump")
        return {"kind": "postgresql", "file": target.name, "sha256": _sha256(target), "bytes": target.stat().st_size}

    raise SystemExit(f"unsupported database URL scheme: {url.split(':', 1)[0]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="destination .tar.gz (default: backups/studio-<utc>.tar.gz)")
    parser.add_argument("--data-root", default=os.environ.get("STUDIO_DATA_ROOT", "./studio-data"))
    parser.add_argument(
        "--database-url",
        default=os.environ.get("STUDIO_DATABASE_URL", "sqlite:///./studio-data/studio.db"),
    )
    args = parser.parse_args(argv)

    data_root = Path(args.data_root).expanduser().resolve()
    if not data_root.is_dir():
        raise SystemExit(f"data root not found: {data_root}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = Path(args.output) if args.output else ROOT / "backups" / f"studio-{stamp}.tar.gz"
    if output.resolve().is_relative_to(data_root) or os.path.lexists(output):
        raise SystemExit("choose a new backup path outside the data root")
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="studio-backup-") as temporary:
        stage = Path(temporary)
        database = _dump_database(args.database_url, stage)

        # The live SQLite file and its WAL/SHM sidecars mutate while the archive
        # is written; the consistent snapshot in `database/` is the real copy.
        sqlite_path = _sqlite_path(args.database_url)
        database_files = (
            {sqlite_path, Path(f"{sqlite_path}-wal"), Path(f"{sqlite_path}-shm")} if sqlite_path is not None else set()
        )

        files: list[dict] = []
        for path in sorted(data_root.rglob("*")):
            relative = path.relative_to(data_root)
            if relative.parts[0] in SKIP_DIRS and len(relative.parts) > 1:
                continue
            if path.resolve() in database_files:
                continue
            if not path.is_file() or path.is_symlink():
                continue
            files.append(
                {
                    "path": str(relative),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )

        manifest = {
            "format": "winding-field-studio-backup/1",
            "created_at": stamp,
            "data_root": str(data_root),
            "database": database,
            "files": files,
            "totals": {"files": len(files), "bytes": sum(item["bytes"] for item in files)},
            "skipped": sorted(SKIP_DIRS),
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))

        with tempfile.NamedTemporaryFile(dir=output.parent) as pending:
            with tarfile.open(fileobj=pending, mode="w:gz", dereference=True) as archive:
                archive.add(stage / "manifest.json", arcname="manifest.json")
                archive.add(stage / database["file"], arcname=f"database/{database['file']}")
                for item in files:
                    source = data_root / item["path"]
                    archive.add(source, arcname=f"payload/{item['path']}", recursive=False)
            pending.flush()
            os.fsync(pending.fileno())
            pending.seek(0)
            verify_backup(pending)
            os.link(pending.name, output)
            directory = os.open(output.parent, os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)

    print(f"backup: {output}")
    print(f"sha256: {_sha256(output)}")
    print(f"files:  {manifest['totals']['files']} ({manifest['totals']['bytes']} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
