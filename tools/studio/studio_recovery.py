"""Rehearse failure and publication with disposable PostgreSQL and loopback HTTPS."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import socket
import ssl
import subprocess
import sys
import tarfile
import tempfile
from contextlib import chdir, contextmanager
from pathlib import Path
from urllib.parse import urlsplit

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.studio.studio_postgres import (
    HOST,
    STUDIO,
    check_demo,
    local_database,
    process,
    queue_demo,
    require,
    services,
    verify_receipts,
    wait_ready,
)


def check_refusal(run, artifacts):
    """An empty queue, a failed solver and a missing image are different outcomes."""
    attempt = run["latest_attempt"]
    require(
        run["operation_id"] == "wf.demo"
        and run["state"] == "EXITED_NO_RECEIPT"
        and run["publication_state"] == "NONE"
        and run["physical_review"] == "UNVALIDATED"
        and run["attempt_count"] == 1
        and attempt["worker_id"]
        and attempt["state"] == "EXITED"
        and attempt["exit_code"] is None
        and attempt["process_identity"] == {}
        and attempt["observation"]["receipts"] == {}
        and artifacts == [],
        "Expected one refused launch without process, receipt or publication",
    )


def refusal(client, path):
    prefix, run_id = path.split("/runs/")
    run = client.get(path).raise_for_status().json()
    response = client.get(prefix + "/artifacts", params={"run_id": run_id})
    check_refusal(run, response.raise_for_status().json()["artifacts"])


def missing_image(root, client, pem):
    _, _, path = queue_demo(client, "missing-image")
    env = {
        k: os.environ[k]
        for k in (
            "PATH",
            "STUDIO_DATA_ROOT",
            "STUDIO_CONTRACT_PATH",
            "STUDIO_API_URL",
            "STUDIO_WORKER_TOKEN",
        )
    }
    env.update(
        STUDIO_WORKER_NAME="no-image-" + secrets.token_hex(12),
        HOME=str(root),
        SSL_CERT_FILE=str(pem),
    )
    log = root / "worker.log"
    with (
        log.open("xb") as out,
        process(
            sys.executable,
            "-I",
            "-B",
            "-c",
            "from studio_worker.main import run; run()",
            env=env,
            stderr=out,
        ) as worker,
    ):

        def finished():
            state = client.get(path + "/state").raise_for_status().json()["state"]
            return state not in {"QUEUED", "DISPATCHED", "RUNNING"}

        wait_ready(worker, finished)
        refusal(client, path)
    require(
        b"launch refused: STUDIO_WORKER_CONTAINER_IMAGE is not set" in log.read_bytes(),
        "Missing worker image refusal",
    )
    return path


@contextmanager
def api(pem, private, bearer):
    """Use a new process, configuration and database connection pool per launch."""
    import httpx

    with socket.socket() as listener:
        listener.bind((HOST, 0))
        listener.listen()
        origin = f"https://{HOST}:{listener.getsockname()[1]}"
        os.environ.update(
            STUDIO_API_URL=origin,
            STUDIO_MCP_ALLOWED_ORIGINS=origin,
            STUDIO_CORS_ORIGINS=origin,
        )
        with (
            process(
                sys.executable,
                "-I",
                "-B",
                "-m",
                "uvicorn",
                "studio_api.main:app",
                "--fd",
                str(listener.fileno()),
                "--no-access-log",
                "--no-proxy-headers",
                "--ssl-certfile",
                pem,
                "--ssl-keyfile",
                private,
                pass_fds=(listener.fileno(),),
                env=os.environ.copy(),
            ) as server,
            httpx.Client(
                base_url=origin,
                verify=ssl.create_default_context(cafile=str(pem)),
                trust_env=False,
                timeout=5,
            ) as client,
        ):

            def ready():
                try:
                    return (
                        client.get("/readyz").raise_for_status().json()["status"]
                        == "ready"
                    )
                except httpx.TransportError:
                    return False

            wait_ready(server, ready)
            listener.close()
            client.headers["Authorization"] = f"Bearer {bearer}"
            yield origin, client


def row_digest(rows):
    """Compare every value, including duplicates and row boundaries."""
    digest = hashlib.sha256()
    count = 0
    for (row,) in rows:
        data = row.encode("utf-8")
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
        count += 1
    return count, digest.hexdigest()


def ledger(url):
    import psycopg
    from psycopg import sql

    with psycopg.connect(url.replace("postgresql+psycopg:", "postgresql:")) as db:
        tables = db.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname='public'"
        ).fetchall()
        result = {}
        for (name,) in tables:
            query = sql.SQL(
                "SELECT to_jsonb(t)::text FROM public.{} AS t ORDER BY 1"
            ).format(sql.Identifier(name))
            result[name] = row_digest(db.execute(query))
        require(
            result["alembic_version"][0] == 1
            and result["runs"][0] == result["attempts"][0] == 2
            and result["artifacts"][0] > 0,
            "Unexpected rehearsal records",
        )
        return result


def index_payload(root):
    """Include all regular files that the production backup should retain."""
    files = {}
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if {"dev", "cache"}.intersection(relative.parts):
            continue
        require(not path.is_symlink(), "Unexpected payload link")
        if path.is_file():
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            files[relative.as_posix()] = (path.stat().st_size, digest)
    return files


def backup(root):
    """Archive only the disposable fixture created in this process."""
    archive = root / "backup.tar.gz"
    for tool, args in (
        ("backup.py", ["--output", archive]),
        ("restore_test.py", [archive]),
    ):
        subprocess.run(
            [sys.executable, "-I", "-B", STUDIO / "tools" / tool, *args],
            check=True,
            timeout=60,
            stdout=subprocess.DEVNULL,
        )
    return archive


def unpack(root: Path, archive: Path):
    """Never extract an archive member into the database cluster."""
    with tarfile.open(archive, "r:gz") as bundle:
        marked = set()
        for member in bundle:
            path = Path(member.name)
            require(
                member.isfile()
                and member.name not in marked
                and member.name == path.as_posix()
                and ".." not in path.parts
                and (
                    member.name in {"manifest.json", "database/studio.sql"}
                    or path.is_relative_to("payload")
                ),
                "Invalid archive member",
            )
            marked.add(member.name)
        bundle.extractall(root, filter="data")


def restore(root, archive, url):
    """Use psql only on the private SQL dump just generated by this rehearsal."""
    unpack(root, archive)
    dump = root / "database/studio.sql"
    parts = urlsplit(url)
    require(
        parts.scheme == "postgresql+psycopg"
        and parts.hostname == HOST
        and parts.port
        and parts.password
        and parts.username == "studio"
        and parts.path == "/postgres",
        "Expected a fresh local cluster",
    )
    subprocess.run(
        [
            "psql",
            "-X",
            "-q",
            "-v",
            "ON_ERROR_STOP=1",
            "--single-transaction",
            "-h",
            HOST,
            "-p",
            str(parts.port),
            "-U",
            "studio",
            "-d",
            "postgres",
            "-f",
            dump,
        ],
        env={"PATH": os.environ["PATH"], "PGPASSWORD": parts.password},
        check=True,
        timeout=60,
    )


# Use the same isolated CLI installation as the demo. Studio does not install
# the scientific reader. The reader opens SQLite in immutable, read-only mode.
MESH_PROBE = """
import hashlib
import json
import sys
from pathlib import Path
from winding_field.surface_mesh import MeshReader

root = Path(sys.argv[1])
binding = (root / "RUN.json").read_bytes()
if json.loads(binding)["schema"] != "winding-mesh-db-v1":
    raise ValueError("Expected mesh database binding")
reader = MeshReader(root)
try:
    reader.validate()
    if binding != (root / "RUN.json").read_bytes():
        raise ValueError("Mesh binding changed during verification")
    print(json.dumps({
        "RUN.json": hashlib.sha256(binding).hexdigest(),
        "MESH.json": reader.manifest_sha,
        "mesh.sqlite": reader.manifest["database_sha256"],
    }))
finally:
    reader.db.close()
"""


def mesh_binding(cli: Path, root: Path, expected: dict[str, str]) -> dict[str, str]:
    """Validate the committed mesh binding independently of Studio's API flag."""
    probe = subprocess.run(
        [cli, "-I", "-B", "-c", MESH_PROBE, root],
        check=True,
        stdout=subprocess.PIPE,
        timeout=60,
    )
    require(json.loads(probe.stdout) == expected, "Mesh payload differs from index")
    return expected


def restored_artifacts(client, path, data, files, expected, cli):
    prefix, run_id = path.split("/runs/")
    output = data / "workspaces" / run_id / "cli-output"
    run = client.get(path).raise_for_status().json()
    digest, checkpoint = verify_receipts(output, run, None)
    result = client.get(prefix + "/artifacts", params={"run_id": run_id})
    artifacts = result.raise_for_status().json()["artifacts"]
    require(
        len(artifacts) == len({item["id"] for item in artifacts}) == expected,
        "Artifact count differs",
    )
    paths = set()
    identities = []
    for item in artifacts:
        name = item["relative_path"]
        relative = Path(name)
        require(
            relative.parts
            and not relative.is_absolute()
            and ".." not in relative.parts
            and relative.as_posix() == name
            and name not in paths,
            "Aliased or invalid artifact path",
        )
        paths.add(name)
        key = (output / relative).relative_to(data).as_posix()
        require(
            item["run_id"] == run_id
            and type(item["bytes"]) is int
            and type(item["verified"]) is bool
            and files.get(key) == (item["bytes"], item["sha256"]),
            "Restored artifact differs",
        )
        identities.append(
            (
                name,
                item["id"],
                item["kind"],
                item["bytes"],
                item["sha256"],
                item["verified"],
            )
        )
    fields = [a for a in artifacts if a["kind"] == "field_receipt"]
    require(len(fields) == 1, "Expected one field receipt")
    field = fields[0]
    require(
        field["verified"] and field["sha256"] == digest, "Unverified restored field"
    )
    require("meshes/RUN.json" in paths, "Missing published mesh binding")
    for item in artifacts:
        require(
            item["verified"]
            or (
                item["relative_path"] == "meshes/RUN.json"
                and item["kind"] == "unknown_receipt"
            ),
            "Unexpected unverified artifact",
        )
    root = output / "meshes"
    hashes = {
        name: files[(root / name).relative_to(data).as_posix()][1]
        for name in ("RUN.json", "MESH.json", "mesh.sqlite")
    }
    return {
        "mesh_binding_sha256": mesh_binding(cli, root, hashes),
        "field_sha256": digest,
        "checkpoint_sha256": checkpoint,
        "artifacts": len(artifacts),
        "artifact_index_sha256": hashlib.sha256(
            json.dumps(sorted(identities), separators=(",", ":")).encode()
        ).hexdigest(),
        "api_verified_count": sum(a["verified"] for a in artifacts),
        "api_unverified_kinds": sorted(
            a["kind"] for a in artifacts if not a["verified"]
        ),
    }


def run(root, cli):
    from tools.qualification import operation_replay
    from tools.studio.studio_loopback import certificate, issuer

    for key in list(os.environ):
        if key.startswith(("STUDIO_", "PG")):
            del os.environ[key]
    os.environ.update(
        STUDIO_ENV="local-check",
        STUDIO_REQUIRE_HTTPS="1",
        STUDIO_AUTH_MODE="oidc",
        STUDIO_OIDC_AUDIENCE="studio",
        STUDIO_WORKER_TOKEN=secrets.token_hex(32),
        STUDIO_PREVIEW_TOKEN=secrets.token_hex(32),
        STUDIO_DATA_ROOT=str(root / "data"),
        no_proxy=HOST,
        NO_PROXY=HOST,
    )
    digest, _ = operation_replay.capture(cli, root)
    pem, private, _ = certificate(root)
    data = root / "data"
    replica = root / "replica"
    replica.mkdir()
    with issuer() as bearer:
        with services(root, cli, "local"):
            with api(pem, private, bearer) as (origin, client):
                negative = missing_image(root, client, pem)
                positive = check_demo(root, origin, pem, bearer, cli, None)
                files = index_payload(data)
                records = ledger(os.environ["STUDIO_DATABASE_URL"])
                published = restored_artifacts(
                    client, positive, data, files, records["artifacts"][0], cli
                )
            # Take the database and filesystem snapshots only after API shutdown.
            records = ledger(os.environ["STUDIO_DATABASE_URL"])
            files = index_payload(data)
            archive = backup(root)

        # The source cluster is now offline. Recreate the original mount path.
        data.rename(root / "offline")
        with local_database(replica) as url:
            os.environ["STUDIO_DATABASE_URL"] = url
            restore(replica, archive, url)
            require(ledger(url) == records, "Restored PostgreSQL rows differ")
            (replica / "payload").rename(data)
            require(index_payload(data) == files, "Restored data differs")
            with api(pem, private, bearer) as (_, client):
                refusal(client, negative)
                products = restored_artifacts(
                    client, positive, data, files, records["artifacts"][0], cli
                )
                require(
                    products == published,
                    "Restored artifact index differs from original",
                )
    return {
        "backup_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "restored": products
        | {
            "tables": len(records),
            "rows": sum(count for count, _ in records.values()),
            "files": len(files),
            "bytes": sum(size for size, _ in files.values()),
        },
        "qualified": False,
        "scope": "local PostgreSQL, HTTPS and host CLI oracle",
        "contract_digest": digest,
        "missing_image": "EXITED_NO_RECEIPT",
        "container_execution": False,
        "remote_worker": False,
        "physical_review": "UNVALIDATED",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli-python", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cli = args.cli_python.absolute()
    output = args.output.absolute()
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="studio-recovery-") as tmp, chdir(tmp):
        report = run(Path(tmp), cli)
    with output.open("x") as stream:
        json.dump(report, stream, sort_keys=True, indent=2)
        stream.write("\n")
