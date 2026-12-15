"""Rehearse failure and publication with disposable PostgreSQL and loopback HTTPS."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import socket
import ssl
import sys
import tempfile
from contextlib import chdir, contextmanager
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.studio_postgres import (
    HOST,
    check_demo,
    process,
    queue_demo,
    require,
    services,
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


def run(root, cli):
    from tools.operation_replay import capture

    from tools.studio_loopback import certificate, issuer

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
    digest, _ = capture(cli, root)
    pem, private, _ = certificate(root)
    with issuer() as bearer, services(root, cli, "local"):
        with api(pem, private, bearer) as (origin, client):
            negative = missing_image(root, client, pem)
            check_demo(root, origin, pem, bearer, cli, None)
        with api(pem, private, bearer) as (_, client):
            refusal(client, negative)
    return {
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
