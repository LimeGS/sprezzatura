"""Rehearse a real PostgreSQL dump and bind restore on an isolated Linux Docker runner."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "tools/docker_backup.py"
ROLES = ("api", "scheduler", "worker", "preview")


def _project(root: Path, name: str) -> dict:
    # Use Studio's pinned control base and database image. No Studio services or GPU are required.
    dockerfile = (ROOT / "deploy/Dockerfile").read_text()
    (control,) = re.findall(r"^FROM (python:[^ ]+@sha256:[a-f0-9]{64}) AS base$", dockerfile, re.MULTILINE)
    compose = (ROOT / "docker-compose.yml").read_text()
    (postgres,) = re.findall(r"^  db:\n    image: (postgres:16-[^\s]+)$", compose, re.MULTILINE)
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


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="studio-check-", dir="/tmp") as tmp:
        work = Path(tmp)
        root = work / "managed"
        root.mkdir()
        sentinel = root / "example receipt.json"
        sentinel.write_bytes(b'{"test":true}\n')
        expected = hashlib.sha256(sentinel.read_bytes()).hexdigest()
        name = "studio-check-" + secrets.token_hex(12)
        config = work / "compose.json"
        config.write_text(json.dumps(_project(root, name)))
        # Do not inherit Compose overrides, dotenv files, remote contexts or service credentials.
        env = {"PATH": os.environ["PATH"], "HOME": tmp, "COMPOSE_PROJECT_NAME": name, "COMPOSE_FILE": str(config)}

        def run(*args, data=None):
            subprocess.run(args, input=data, cwd=work, env=env, check=True)

        docker = ("docker", "compose")
        backup = work / "backup"
        try:
            run(*docker, "up", "--wait", "--wait-timeout", "90", "db")
            run(*docker, "up", "--no-deps", *ROLES)
            run(
                *docker,
                "exec",
                "-T",
                "db",
                "psql",
                "-X",
                "-v",
                "ON_ERROR_STOP=1",
                "-U",
                "studio",
                "studio",
                data=b"CREATE TABLE alembic_version(version_num text primary key);\n"
                b"INSERT INTO alembic_version VALUES ('synthetic_head');\n"
                b"CREATE TABLE projects(id serial primary key, name text);\n"
                b"INSERT INTO projects(name) VALUES ('probe_project');\n",
            )
            run(sys.executable, "-I", HELPER, "create", backup)
            manifest = json.loads((backup / "manifest.json").read_bytes())
            if (
                manifest["files"] != {sentinel.name: expected}
                or b"probe_project" not in (backup / "database.sql").read_bytes()
            ):
                raise ValueError("backup omitted a known artifact or database row")
            print(json.dumps({"test": "synthetic Compose restore", "images": manifest["images"]}), flush=True)
        finally:
            run(*docker, "down", "--volumes", "--timeout", "10")
        # Destroy the source fixture before replaying the archive.
        sentinel.unlink()
        root.rmdir()
        run(sys.executable, "-I", HELPER, "restore-test", backup)


if __name__ == "__main__":
    main()
