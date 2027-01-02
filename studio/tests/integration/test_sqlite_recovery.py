"""Rehearse an installed Studio SQLite upgrade and rollback using only disposable data."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
import tarfile
from contextlib import closing
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool
from studio_api.models import Artifact, Project, Run
from studio_api.services.artifacts import artifact_path
from studio_api.settings import settings

ROOT = Path(__file__).resolve().parents[2]
BASE = "1e95682f688d"
PREVIOUS_HEAD = "20261111_import_roots"
HEAD = "20270101_audit_lookup_index"
DROPPED_TABLES = ("bundle_members", "annotations", "credential_refs")
PAYLOAD = b'{"stage":"fixture","verified":true}\n'


def test_stopped_sqlite_upgrade_and_restore(tmp_path, monkeypatch):
    data = tmp_path / "managed"
    database = data / "studio.db"
    receipt = data / "workspaces/run/cli-output/receipt.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_bytes(PAYLOAD)
    monkeypatch.setattr(settings(), "data_root", data)
    url = f"sqlite:///{database}"
    env = {"STUDIO_DATABASE_URL": url, "STUDIO_DATA_ROOT": str(data)}
    archive = tmp_path / "snapshot.tar.gz"
    # Keep the installed Alembic environment away from the checkout's dotenv and the test client's DB.
    shutil.copytree(ROOT / "migrations", tmp_path / "migrations")

    def run(*args):
        subprocess.run([sys.executable, "-I", *args], cwd=tmp_path, env=env, check=True)

    def migrate(revision):
        run("-m", "alembic", "-c", ROOT / "alembic.ini", "upgrade", revision)

    def verify(upgraded):
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
            assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
            assert db.execute("PRAGMA foreign_key_check").fetchall() == []
            assert db.execute("SELECT version_num FROM alembic_version").fetchall() == [(HEAD if upgraded else BASE,)]
            assert bool(db.execute("SELECT 1 FROM sqlite_master WHERE name='import_roots'").fetchone()) == upgraded
            for dropped in DROPPED_TABLES:
                present = bool(
                    db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (dropped,)).fetchone()
                )
                assert present == (not upgraded)
            assert {table: db.execute(f"SELECT * FROM {table}").fetchall() for table in tables} == original
        with Session(create_engine(url, poolclass=NullPool)) as session:
            artifact = session.get(Artifact, "artifact")
            run_record = session.get(Run, artifact.run_id)
            assert session.get(Project, run_record.project_id).slug == "recovery"
            assert (run_record.execution_state, run_record.numerical_state) == ("COMPLETED", "RECORDED")
            assert (run_record.publication_state, run_record.physical_review) == ("PUBLISHED", "UNVALIDATED")
            restored = artifact_path(artifact, run_record).read_bytes()
            assert restored == PAYLOAD and hashlib.sha256(restored).hexdigest() == artifact.sha256

    tables = ("projects", "runs", "artifacts")
    migrate(BASE)
    with closing(sqlite3.connect(database)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        db.execute("PRAGMA wal_autocheckpoint=0")
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript("""
            INSERT INTO projects (id, slug, name, created_by, created_at, updated_at)
            VALUES ('project', 'recovery', 'Recovery', 'fixture', '2026-01-01', '2026-01-01');
            INSERT INTO runs (id, project_id, name, operation_id, request, frozen_request, workspace_rel,
                              state, execution_state, publication_state, numerical_state, physical_review,
                              revision, stop_requested, created_by, created_at, updated_at)
            VALUES ('run', 'project', 'Example', 'wf.run', '{}', '{}', 'workspaces/run', 'COMPLETED',
                    'COMPLETED', 'PUBLISHED', 'RECORDED', 'UNVALIDATED', 1, 0, 'fixture', '2026-01-01', '2026-01-01');
        """)
        db.execute(
            """INSERT INTO artifacts (id, project_id, run_id, kind, relative_path, sha256, bytes, verified,
                                      metadata, created_at)
               VALUES ('artifact', 'project', 'run', 'receipt', 'receipt.json', ?, ?, 1, '{}', '2026-01-01')""",
            (hashlib.sha256(PAYLOAD).hexdigest(), len(PAYLOAD)),
        )
        db.commit()
        original = {table: db.execute(f"SELECT * FROM {table}").fetchall() for table in tables}
        assert (data / "studio.db-wal").stat().st_size > 0
        # No active write transaction. A closed connection would checkpoint the remaining WAL.
        run(ROOT / "tools/backup.py", "--output", archive)

    run(ROOT / "tools/restore_test.py", archive)
    migrate("head")
    verify(upgraded=True)
    with closing(sqlite3.connect(database)) as db:
        db.execute("UPDATE projects SET name='Newer data'")
        db.commit()
    receipt.write_bytes(b"newer")
    data.rename(tmp_path / "after-upgrade")

    stage = tmp_path / "extracted"
    with tarfile.open(archive) as snapshot:
        snapshot.extractall(stage, filter="data")
    manifest = json.loads((stage / "manifest.json").read_bytes())
    assert manifest["database"]["kind"] == "sqlite"
    assert [entry["path"] for entry in manifest["files"]] == [receipt.relative_to(data).as_posix()]
    (stage / "payload").rename(data)
    (stage / "database" / manifest["database"]["file"]).rename(database)
    assert hashlib.sha256(database.read_bytes()).hexdigest() == manifest["database"]["sha256"]
    verify(upgraded=False)


def test_drop_unused_tables_migration_roundtrip_and_zero_drift(tmp_path):
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext
    from sqlalchemy import inspect as sa_inspect
    from studio_api.db import Base

    shutil.copytree(ROOT / "migrations", tmp_path / "migrations")
    data = tmp_path / "managed"
    data.mkdir()
    database = data / "roundtrip.db"
    url = f"sqlite:///{database}"
    env = {"STUDIO_DATABASE_URL": url, "STUDIO_DATA_ROOT": str(data)}

    def alembic_cmd(*args):
        subprocess.run(
            [sys.executable, "-I", "-m", "alembic", "-c", ROOT / "alembic.ini", *args],
            cwd=tmp_path,
            env=env,
            check=True,
        )

    def table_names(db_path: Path) -> set[str]:
        eng = create_engine(f"sqlite:///{db_path}", poolclass=NullPool)
        try:
            return set(sa_inspect(eng).get_table_names())
        finally:
            eng.dispose()

    # 1. Upgrade to previous head, confirm the three legacy tables exist.
    alembic_cmd("upgrade", PREVIOUS_HEAD)
    assert set(DROPPED_TABLES).issubset(table_names(database))

    # 2. Upgrade to head, confirm the three tables are removed and zero schema drift remains.
    alembic_cmd("upgrade", "head")
    assert set(DROPPED_TABLES).isdisjoint(table_names(database))
    eng = create_engine(url, poolclass=NullPool)
    try:
        with eng.connect() as conn:
            mc = MigrationContext.configure(conn, opts={"compare_type": True})
            assert compare_metadata(mc, Base.metadata) == []
    finally:
        eng.dispose()

    # 3. Downgrade to previous head, confirm the three tables are recreated, then re-upgrade cleanly.
    alembic_cmd("downgrade", PREVIOUS_HEAD)
    assert set(DROPPED_TABLES).issubset(table_names(database))
    alembic_cmd("upgrade", "head")
    assert set(DROPPED_TABLES).isdisjoint(table_names(database))

    # 4. Fresh init_db() omits the three tables and upgrade() is idempotent when tables are already absent.
    fresh_db = data / "fresh.db"
    fresh_url = f"sqlite:///{fresh_db}"
    fresh_env = {"STUDIO_DATABASE_URL": fresh_url, "STUDIO_DATA_ROOT": str(data)}
    subprocess.run(
        [sys.executable, "-I", "-c", "from studio_api.db import init_db; init_db()"],
        cwd=tmp_path,
        env=fresh_env,
        check=True,
    )
    assert set(DROPPED_TABLES).isdisjoint(table_names(fresh_db))
    subprocess.run(
        [sys.executable, "-I", "-m", "alembic", "-c", ROOT / "alembic.ini", "stamp", PREVIOUS_HEAD],
        cwd=tmp_path,
        env=fresh_env,
        check=True,
    )
    subprocess.run(
        [sys.executable, "-I", "-m", "alembic", "-c", ROOT / "alembic.ini", "upgrade", "head"],
        cwd=tmp_path,
        env=fresh_env,
        check=True,
    )
    assert set(DROPPED_TABLES).isdisjoint(table_names(fresh_db))


def test_alembic_revisions_fit_postgres_version_column():
    import re

    versions_dir = ROOT / "migrations" / "versions"
    revisions = []
    for path in sorted(versions_dir.glob("*.py")):
        match = re.search(r'^revision\s*=\s*"([^"]+)"', path.read_text(), re.MULTILINE)
        assert match, f"missing revision in {path}"
        rev = match.group(1)
        assert len(rev) <= 32, f"Alembic revision {rev!r} exceeds PostgreSQL VARCHAR(32) limit ({len(rev)} chars)"
        revisions.append(rev)
    assert HEAD in revisions
    assert len(HEAD) <= 32
