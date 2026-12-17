"""Snapshot a stopped Compose stack and rehearse recovery without mounting live data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlsplit

WRITERS = ("api", "scheduler", "worker", "preview")
DUMP = 'pg_dump --no-owner --no-privileges -U "$POSTGRES_USER" "$POSTGRES_DB"'
RESTORE = (
    """
set -eu
dir=$(mktemp -d)
initdb -D "$dir" -U studio --auth-local=trust --auth-host=reject </dev/null >/dev/null
pg_ctl -D "$dir" -l "$dir/server.log" -o "-c listen_addresses='' -k $dir" -w start </dev/null >/dev/null
trap 'pg_ctl -D "$dir" -m fast -w stop >/dev/null' EXIT
export PGHOST="$dir" POSTGRES_USER=studio POSTGRES_DB=studio
createdb -U studio studio </dev/null
psql -X -q -v ON_ERROR_STOP=1 -U studio studio >/dev/null
test -n "$(psql -XAt -U studio studio -c 'SELECT version_num FROM alembic_version')"
"""
    + DUMP
)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _database_digest(path: Path) -> str:
    # Patched pg_dump generates a fresh psql restriction key on every run.
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            if not re.fullmatch(rb"\\(?:un)?restrict [0-9a-zA-Z]+\n", line):
                digest.update(line)
    return digest.hexdigest()


def _setting(container: dict, key: str) -> str:
    (value,) = [x.split("=", 1)[1] for x in container["Config"]["Env"] if x.startswith(key + "=")]
    return value


def _inspect() -> tuple[dict, Path]:
    ids = subprocess.check_output(["docker", "compose", "ps", "--all", "--quiet", *WRITERS, "db"]).split()
    if len(ids) != len(WRITERS) + 1:
        raise ValueError("expected one existing container per backend service")
    # Never log inspection output. It also contains service credentials.
    info = json.loads(subprocess.check_output(["docker", "inspect", *ids]))
    services = {item["Config"]["Labels"]["com.docker.compose.service"]: item for item in info}
    if set(services) != {*WRITERS, "db"} or services["db"]["State"]["Status"] != "running":
        raise ValueError("expected the Studio stack with a running database")
    database = urlsplit(_setting(services["api"], "STUDIO_DATABASE_URL"))
    if (
        database.scheme not in ("postgresql+psycopg", "postgresql")
        or database.hostname != "db"
        or database.port not in (None, 5432)
        or database.query
        or database.fragment
        or unquote(database.path) != "/" + _setting(services["db"], "POSTGRES_DB")
        or unquote(database.username or "") != _setting(services["db"], "POSTGRES_USER")
    ):
        raise ValueError("API database does not match the bundled Compose database")
    root = Path(_setting(services["api"], "STUDIO_DATA_ROOT"))
    if not root.is_absolute() or not root.name or ".." in root.parts:
        raise ValueError("invalid data root")
    for service in WRITERS:
        item = services[service]
        if item["State"]["Status"] != "exited":
            raise ValueError(f"stop {service} before backup")
        if service != "worker" and any(v["Source"] == "/var/run/docker.sock" for v in item["Mounts"]):
            raise ValueError(f"unexpected {service} Docker socket")
        mounts = [v for v in item["Mounts"] if v["Destination"] == str(root)]
        if (
            _setting(item, "STUDIO_DATA_ROOT") != str(root)
            or len(mounts) != 1
            or mounts[0]["Type"] != "bind"
            or mounts[0]["Source"] != str(root)
        ):
            raise ValueError(f"{service} managed bind differs from the data root")
    name = _setting(services["worker"], "STUDIO_WORKER_NAME")[:128]
    if subprocess.check_output(["docker", "ps", "-q", "--filter", f"label=studio.worker={name}"]).strip():
        raise ValueError("wait for sibling CLI jobs to stop")
    return services, root


def _inventory(command: list[str], root: Path) -> dict[str, str]:
    # NUL termination preserves spaces, newlines and backslashes in file names.
    script = """
cd "$1"
unsupported=$(find . ! -type d ! -type f -printf x -quit)
if [ -n "$unsupported" ]; then
    echo "refusing links or special files in the data root" >&2
    exit 1
fi
find . -type f -exec sha256sum --zero -- {} +
"""
    entries = subprocess.check_output([*command, "sh", "-ec", script, "sh", str(root)])
    files = {}
    for entry in entries.split(b"\0"):
        if entry:
            digest, sep, name = entry.partition(b"  ./")
            if not sep or not name or not re.fullmatch(rb"[0-9a-f]{64}", digest):
                raise ValueError("invalid managed file inventory")
            files[os.fsdecode(name)] = digest.decode("ascii")
    if not files:
        raise ValueError("empty managed data root")
    return files


def create(directory: Path) -> None:
    services, root = _inspect()
    if directory.resolve().is_relative_to(root):
        raise ValueError("choose a backup directory outside the data root")
    directory.mkdir(mode=0o700)
    api = services["api"]
    # Use the original image and container mounts even if Compose overrides have changed.
    read = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--network",
        "none",
        "--read-only",
        "--volumes-from",
        api["Id"] + ":ro",
        api["Image"],
    ]
    files = _inventory(read, root)
    database = directory / "database.sql"
    payload = directory / "data.tar.gz"
    with database.open("xb") as out:
        subprocess.run(["docker", "exec", services["db"]["Id"], "sh", "-ec", DUMP], stdout=out, check=True)
    if not database.stat().st_size:
        raise ValueError("empty database dump")
    with payload.open("xb") as out:
        subprocess.run([*read, "tar", "--hard-dereference", "-czf", "-", "-C", str(root), "."], stdout=out, check=True)
    current, current_root = _inspect()
    if root != current_root or any(item["Id"] != current[name]["Id"] for name, item in services.items()):
        raise ValueError("deployment changed while taking backup")
    manifest = {
        "data_root": str(root),
        "containers": {name: item["Id"] for name, item in services.items()},
        "images": {name: item["Image"] for name, item in services.items()},
        "files": files,
        "sha256": {path.name: _digest(path) for path in (database, payload)},
    }
    with (directory / "manifest.json").open("x") as out:
        json.dump(manifest, out, sort_keys=True, indent=2)


def _restore_payload(archive: Path, destination: Path, expected: dict[str, str]) -> None:
    seen = set()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            path = Path(member.name)
            if path.is_absolute() or ".." in path.parts or not (member.isfile() or member.isdir()):
                raise ValueError("unsafe backup entry")
            if member.isfile():
                if str(path) not in expected or path in seen:
                    raise ValueError("unexpected or duplicate file")
                seen.add(path)
            tar.extract(member, destination, filter="data")
    if not expected or len(seen) != len(expected) or any(_digest(destination / p) != expected[str(p)] for p in seen):
        raise ValueError("missing or corrupt managed files")


def restore_test(directory: Path) -> None:
    manifest = json.loads((directory / "manifest.json").read_bytes())
    database = directory / "database.sql"
    payload = directory / "data.tar.gz"
    image = manifest["images"]["db"]
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise ValueError("invalid PostgreSQL image ID")
    for path in (database, payload):
        if not path.stat().st_size or _digest(path) != manifest["sha256"][path.name]:
            raise ValueError(f"corrupt {path.name}")
    with tempfile.TemporaryDirectory(prefix="studio-rehearsal-") as tmp:
        _restore_payload(payload, Path(tmp) / "payload", manifest["files"])
        # A one-shot PostgreSQL cluster with no network, host mounts or service credentials.
        replay = Path(tmp) / "replay.sql"
        with database.open("rb") as source, replay.open("xb") as restored:
            subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--pull=never",
                    "-i",
                    "--network",
                    "none",
                    "--user",
                    "postgres",
                    "--entrypoint",
                    "sh",
                    image,
                    "-ec",
                    RESTORE,
                ],
                stdin=source,
                stdout=restored,
                stderr=subprocess.PIPE,
                check=True,
            )
        if _database_digest(replay) != _database_digest(database):
            raise ValueError("restored database dump differs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("create", "restore-test"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "create":
        create(args.directory)
    else:
        restore_test(args.directory)
    print(f"{args.action} complete. Manifest SHA-256 {_digest(args.directory / 'manifest.json')}")


if __name__ == "__main__":
    main()
