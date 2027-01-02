"""Rehearse a real PostgreSQL dump and bind restore on an isolated Linux Docker runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "tools/docker_backup.py"
ROLES = ("api", "scheduler", "worker", "preview")


def _project(root: Path, name: str) -> dict:
    # Use Studio's pinned control base and database image. No Studio services or GPU are required.
    dockerfile = (ROOT / "deploy/Dockerfile").read_text()
    (control,) = re.findall(r"^FROM (python:[^ ]+@sha256:[a-f0-9]{64}) AS python-runtime$", dockerfile, re.MULTILINE)
    compose = (ROOT / "docker-compose.yml").read_text()
    (postgres,) = re.findall(r"^  db:\n    image: (postgres:16-[^\s@]+@sha256:[a-f0-9]{64})$", compose, re.MULTILINE)
    password = secrets.token_hex(24)
    services = {
        "db": {
            "image": postgres,
            "network_mode": "none",
            "environment": {"POSTGRES_USER": "studio", "POSTGRES_DB": "studio", "POSTGRES_PASSWORD": password},
            # The initial setup server only listens on a Unix socket.
            "healthcheck": {
                "test": ["CMD", "pg_isready", "-h", "127.0.0.1", "-U", "studio", "-d", "studio"],
                "interval": "1s",
                "timeout": "3s",
                "retries": 60,
            },
        },
    }
    for role in ROLES:
        env = {"STUDIO_DATA_ROOT": str(root)}
        if role == "api":
            env["STUDIO_DATABASE_URL"] = f"postgresql+psycopg://studio:{password}@db:5432/studio"
        if role == "worker":
            env["STUDIO_WORKER_NAME"] = name
        services[role] = {
            "image": control,
            "command": ["/bin/true"],
            "network_mode": "none",
            "environment": env,
            "volumes": [{"type": "bind", "source": str(root), "target": str(root), "read_only": role == "preview"}],
        }
    return {"services": services}


BASE = "1e95682f688d"
HEAD = "20270101_audit_lookup_index"
PSQL = ("docker", "compose", "exec", "-T", "db", "psql", "-XqAt", "-v", "ON_ERROR_STOP=1", "-U", "studio", "studio")
PAYLOAD = b'{"test":true}\n'


def _check_ledger(work: Path, env: dict, revision: str, sentinel: Path) -> None:
    query = b"""
        SELECT version_num, to_regclass('public.import_roots') IS NOT NULL,
               to_regclass('public.bundle_members') IS NOT NULL,
               to_regclass('public.annotations') IS NOT NULL,
               to_regclass('public.credential_refs') IS NOT NULL,
               p.name, r.workspace_rel, r.execution_state, r.publication_state, r.numerical_state, r.physical_review,
               a.relative_path, a.verified, a.sha256, a.bytes
        FROM alembic_version CROSS JOIN projects p
        JOIN runs r ON r.project_id=p.id
        JOIN artifacts a ON a.run_id=r.id AND a.project_id=p.id;
    """
    record = subprocess.check_output(PSQL, cwd=work, env=env, input=query).decode().splitlines()
    digest = hashlib.sha256(PAYLOAD).hexdigest()
    has_import_roots = "t" if revision == HEAD else "f"
    has_dropped = "f" if revision == HEAD else "t"
    expected = (
        f"{revision}|{has_import_roots}|{has_dropped}|{has_dropped}|{has_dropped}|probe_project|workspaces/run|"
        f"COMPLETED|PUBLISHED|RECORDED|UNVALIDATED|receipt.json|t|{digest}|{len(PAYLOAD)}"
    )
    if record != [expected] or sentinel.read_bytes() != PAYLOAD:
        raise ValueError("schema, run, publication or restored artifact differs")


def main(*, upgrade: bool = False) -> None:
    with tempfile.TemporaryDirectory(prefix="studio-check-", dir="/tmp") as tmp:
        work = Path(tmp)
        root = work / "managed"
        root.mkdir()
        sentinel = root / ("workspaces/run/cli-output/receipt.json" if upgrade else "example receipt.json")
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.write_bytes(PAYLOAD)
        expected = hashlib.sha256(sentinel.read_bytes()).hexdigest()
        name = "studio-check-" + secrets.token_hex(12)
        config = work / "compose.json"
        project = _project(root, name)
        socket = work / "postgres"
        if upgrade:
            # Alembic uses a private Unix socket. Never publish a port or use a host database.
            socket.mkdir()
            project["services"]["db"]["volumes"] = [
                {"type": "bind", "source": str(socket), "target": "/var/run/postgresql"}
            ]
            shutil.copytree(ROOT / "migrations", work / "migrations")
        config.write_text(json.dumps(project))
        # Do not inherit Compose overrides, dotenv files, remote contexts or service credentials.
        env = {"PATH": os.environ["PATH"], "HOME": tmp, "COMPOSE_PROJECT_NAME": name, "COMPOSE_FILE": str(config)}

        def run(*args, data=None):
            subprocess.run(args, input=data, cwd=work, env=env, check=True)

        def migrate(revision):
            subprocess.run(
                [sys.executable, "-I", "-m", "alembic", "-c", ROOT / "alembic.ini", "upgrade", revision],
                cwd=work,
                env=env
                | {
                    "STUDIO_DATA_ROOT": str(root),
                    "STUDIO_DATABASE_URL": f"postgresql+psycopg://studio@/studio?host={socket}",
                },
                check=True,
            )

        docker = ("docker", "compose")
        backup = work / "backup"
        try:
            run(*docker, "up", "--wait", "--wait-timeout", "90", "db")
            run(*docker, "up", "--no-deps", *ROLES)
            if upgrade:
                migrate(BASE)
                run(
                    *PSQL,
                    data=f"""
                    INSERT INTO projects (id, slug, name, created_by, created_at, updated_at)
                    VALUES ('project', 'recovery', 'probe_project', 'fixture', now(), now());
                    INSERT INTO runs (id, project_id, name, operation_id, request, frozen_request, workspace_rel,
                                      state, execution_state, publication_state, numerical_state, physical_review,
                                      revision, stop_requested, created_by, created_at, updated_at)
                    VALUES ('run', 'project', 'Example', 'wf.run', '{{}}', '{{}}', 'workspaces/run', 'COMPLETED',
                            'COMPLETED', 'PUBLISHED', 'RECORDED', 'UNVALIDATED', 1, false, 'fixture', now(), now());
                    INSERT INTO artifacts (id, project_id, run_id, kind, relative_path, sha256, bytes, verified,
                                           metadata, created_at)
                    VALUES ('artifact', 'project', 'run', 'receipt', 'receipt.json', '{expected}', {len(PAYLOAD)},
                            true, '{{}}', now());
                """.encode(),
                )
                _check_ledger(work, env, BASE, sentinel)
            else:
                run(
                    *PSQL,
                    data=b"CREATE TABLE alembic_version(version_num text primary key);\n"
                    b"INSERT INTO alembic_version VALUES ('synthetic_head');\n"
                    b"CREATE TABLE projects(id serial primary key, name text);\n"
                    b"INSERT INTO projects(name) VALUES ('probe_project');\n",
                )
            run(sys.executable, "-I", HELPER, "create", backup)
            manifest = json.loads((backup / "manifest.json").read_bytes())
            if (
                manifest["files"] != {sentinel.relative_to(root).as_posix(): expected}
                or b"probe_project" not in (backup / "database.sql").read_bytes()
            ):
                raise ValueError("backup omitted a known artifact or database row")
        finally:
            run(*docker, "down", "--volumes", "--timeout", "10")
        # Destroy the source fixture before replaying the archive.
        shutil.rmtree(root)
        run(sys.executable, "-I", HELPER, "restore-test", backup)

        if upgrade:
            # Replay the verified fixture on fresh databases before and after migration.
            for migrate_copy in (True, False):
                with tarfile.open(backup / "data.tar.gz") as archive:
                    archive.extractall(root, filter="data")
                try:
                    run(*docker, "up", "--pull", "never", "--wait", "--wait-timeout", "90", "db")
                    db = subprocess.check_output([*docker, "ps", "-q", "db"], cwd=work, env=env).decode().strip()
                    image = subprocess.check_output(
                        ["docker", "inspect", "--format", "{{.Image}}", db], cwd=work, env=env
                    )
                    if image.decode().strip() != manifest["images"]["db"]:
                        raise ValueError("PostgreSQL image changed during rehearsal")
                    run(*PSQL, data=(backup / "database.sql").read_bytes())
                    _check_ledger(work, env, BASE, sentinel)
                    if migrate_copy:
                        migrate("head")
                        _check_ledger(work, env, HEAD, sentinel)
                        run(*PSQL, data=b"UPDATE projects SET name='post_upgrade';")
                        sentinel.write_bytes(b"post_upgrade")
                finally:
                    run(*docker, "down", "--volumes", "--timeout", "10")
                shutil.rmtree(root)
        scope = "Studio PostgreSQL upgrade and rollback" if upgrade else "synthetic Compose restore"
        print(json.dumps({"test": scope, "images": manifest["images"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upgrade", action="store_true", help="exercise both installed Studio Alembic revisions")
    main(upgrade=parser.parse_args().upgrade)
