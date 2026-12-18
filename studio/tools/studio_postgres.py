"""Additional disposable PostgreSQL checks for studio_loopback. Test data only."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier

STUDIO = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"


def rehearsal_env(root: Path, *, production: bool) -> dict[str, str]:
    """Only disposable local checks can use the historical worker routes."""
    return {
        "STUDIO_ENV": "production" if production else "local-check",
        "STUDIO_NATIVE_ONLY": "1" if production else "0",
        "STUDIO_REQUIRE_HTTPS": "1",
        "STUDIO_AUTH_MODE": "oidc",
        "STUDIO_OIDC_AUDIENCE": "studio",
        "STUDIO_WORKER_TOKEN": secrets.token_hex(32),
        "STUDIO_PREVIEW_TOKEN": secrets.token_hex(32),
        "STUDIO_DATA_ROOT": str(root / "data"),
        "no_proxy": HOST,
        "NO_PROXY": HOST,
    }


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


@contextmanager
def process(*args, env, sig=signal.SIGTERM, **options):
    with subprocess.Popen(args, env=env, **options) as child:
        try:
            yield child
        finally:
            if child.poll() is None:
                child.send_signal(sig)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    raise


def wait_ready(child, probe):
    deadline = time.monotonic() + 30
    while child.poll() is None and time.monotonic() < deadline:
        if probe():
            return
        time.sleep(0.1)
    raise RuntimeError("Disposable service failed to start")


@contextmanager
def local_database(root):
    """No external database URL. Restrict TCP to loopback and require SCRAM."""
    with socket.socket() as listener:
        listener.bind((HOST, 0))
        port = str(listener.getsockname()[1])
    secret = root / "db-password"
    secret.write_text(secrets.token_hex(32))
    data = root / "pgdata"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PG", "STUDIO_"))}
    user = ["-U", "studio"]
    address = ["-h", HOST, "-p", port]
    auth = ["--auth-host=scram-sha-256", "--auth-local=reject"]
    init = ["initdb", "-D", data, *user, "--pwfile", secret, *auth]
    subprocess.run(
        [*init, "--no-locale", "-E", "UTF8"],
        check=True,
        env=env,
        stdout=subprocess.DEVNULL,
        timeout=60,
    )
    command = ["postgres", "-D", data, *address, "-k", ""]
    with process(
        *command,
        "-c",
        "shared_buffers=16MB",
        "-c",
        "jit=off",
        env=env,
        sig=signal.SIGINT,
    ) as server:

        def ready():
            probe = ["pg_isready", "-q", *address, *user, "-d", "postgres"]
            return subprocess.run(probe, check=False, env=env, timeout=5).returncode == 0

        wait_ready(server, ready)
        yield f"postgresql+psycopg://studio:{secret.read_text()}@{HOST}:{port}/postgres"


def docker_env(root):
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(root),
        "DOCKER_HOST": f"unix:///run/user/{os.getuid()}/docker.sock",
    }
    security = subprocess.check_output(["docker", "info", "--format", "{{json .SecurityOptions}}"], env=env, timeout=30)
    require(
        os.getuid() and "name=rootless" in json.loads(security),
        "Use a local rootless daemon",
    )
    return env


@contextmanager
def docker_database(root):
    """Use the same private Unix socket and Compose fixture as the restore gate."""
    from studio.tools.check_docker_backup import _project

    name = "studio-postgres-" + secrets.token_hex(12)
    directory = root / "pg"
    directory.mkdir()
    service = _project(root, name)["services"]["db"]
    service["volumes"] = [f"{directory}:/var/run/postgresql"]
    config = root / "compose.json"
    config.write_text(json.dumps({"services": {"db": service}}))
    env = docker_env(root)
    compose = ["docker", "compose", "-f", config, "-p", name]
    try:
        subprocess.run(
            [*compose, "up", "--wait", "--wait-timeout", "90", "db"],
            check=True,
            env=env,
            timeout=180,
        )
        yield f"postgresql+psycopg://studio@/studio?host={directory}"
    finally:
        subprocess.run(
            [*compose, "down", "--volumes", "--timeout", "10"],
            check=True,
            env=env,
            timeout=45,
        )


@contextmanager
def services(root: Path, cli: Path, backend: str):
    """Migrate the fresh database before application startup. Run preview separately."""
    import httpx

    for key in list(os.environ):
        if key.startswith("PG"):
            del os.environ[key]
    database = {"local": local_database, "docker": docker_database}[backend]
    with database(root) as url, socket.socket() as listener:
        os.environ["STUDIO_DATABASE_URL"] = url
        shutil.copytree(STUDIO / "migrations", root / "migrations")
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-m",
                "alembic",
                "-c",
                STUDIO / "alembic.ini",
                "upgrade",
                "head",
            ],
            check=True,
            cwd=root,
            timeout=60,
        )
        listener.bind((HOST, 0))
        listener.listen()
        origin = f"http://{HOST}:{listener.getsockname()[1]}"
        os.environ["STUDIO_PREVIEW_URL"] = origin
        env = {
            k: v
            for k, v in os.environ.items()
            if k in {"STUDIO_DATA_ROOT", "STUDIO_PREVIEW_TOKEN", "STUDIO_CONTRACT_PATH"} or not k.startswith("STUDIO_")
        }
        env.update(
            WINDING_FIELD_CLI_PYTHON=str(cli),
            WINDING_FIELD_CLI_BIN=str(cli.with_name("winding-field")),
            CUDA_VISIBLE_DEVICES="",
        )
        with (
            process(
                sys.executable,
                "-I",
                "-B",
                "-m",
                "uvicorn",
                "studio_preview.main:app",
                "--fd",
                str(listener.fileno()),
                "--no-access-log",
                pass_fds=(listener.fileno(),),
                env=env,
            ) as preview,
            httpx.Client(base_url=origin, trust_env=False, timeout=1) as client,
        ):

            def ready():
                try:
                    return client.get("/healthz").raise_for_status().json()["service"] == "studio-preview"
                except httpx.TransportError:
                    return False

            wait_ready(preview, ready)
            listener.close()
            try:
                yield
            finally:
                from studio_api.db import reset_engine

                reset_engine()


def host_demo(client, run_id, output, cli):
    """Run the explicit host oracle. This test never changes the production launcher."""
    from studio_worker.launcher import validate_cli_argv

    # Two workers race for one queued run. PostgreSQL must commit one owner.
    start = Barrier(2, timeout=15)

    def claim(name):
        payload = {"name": name, "token": os.environ["STUDIO_WORKER_TOKEN"]}
        registration = client.post("/v1/workers/register", json=payload).raise_for_status()
        headers = {"X-Worker-Token": registration.json()["token"]}
        start.wait()
        response = client.post("/v1/workers/claim", headers=headers).raise_for_status()
        return headers, response.json()["assignment"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(claim, ("first", "second")))
    ((owner, job),) = [row for row in results if row[1] is not None]
    (idle,) = [headers for headers, result in results if result is None]
    client.headers.update(owner)
    require(job["run_id"] == run_id and job["operation_id"] == "wf.demo", "Wrong assignment")
    require(
        Path(job["workspace"]) == output.parent and Path(job["output_path"]) == output,
        "Expected the managed workspace",
    )
    argv = validate_cli_argv(job["argv"])
    require(
        argv[0] == "demo"
        and argv[argv.index("--device") + 1] == "cpu"
        and argv[argv.index("--prediction") + 1] == "classical"
        and argv[argv.index("--output") + 1] == str(output),
        "Unexpected demo arguments",
    )
    attempt = "/v1/workers/attempts/" + job["attempt_id"]
    token = {"fencing_token": job["fencing_token"]}
    rejected = client.post(attempt + "/heartbeat", headers=idle, json={})
    require(
        rejected.status_code == 404 and rejected.json()["error"]["code"] == "ATTEMPT_NOT_FOUND",
        "A different worker could access the attempt",
    )
    beat = client.post(attempt + "/heartbeat", json=token).raise_for_status().json()
    require(
        beat["state"] == "RUNNING" and beat["fencing_token"] == job["fencing_token"],
        "Heartbeat did not start the attempt",
    )
    env = {k: v for k, v in os.environ.items() if k in {"HOME", "PATH", "LANG", "TMPDIR"}}
    env.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        WINDING_FLATBOI_OFFLINE="1",
    )
    subprocess.run(
        [cli, "-I", "-m", "winding_field", *argv],
        check=True,
        timeout=180,
        env=env,
        cwd=output.parent,
        stdout=subprocess.DEVNULL,
    )
    completion = token | {"exit_code": 0, "killed": False}
    done = client.post(attempt + "/complete", json=completion).raise_for_status().json()
    require(done["run_state"] == "COMPLETED", "Host demo did not complete")
    replay = client.post(attempt + "/complete", json=completion).raise_for_status().json()
    require(replay.get("idempotent") is True, "Repeated completion was not idempotent")


@contextmanager
def clean_attempts(env, name):
    """Limit cleanup to the worker randomly named for this single rehearsal."""
    try:
        yield
    finally:
        listed = subprocess.check_output(
            [
                "docker",
                "ps",
                "-aq",
                "--no-trunc",
                "--filter",
                f"label=studio.worker={name}",
            ],
            text=True,
            env=env,
            timeout=15,
        ).split()
        if listed:
            require(
                all(re.fullmatch("[0-9a-f]{64}", cid) for cid in listed),
                "Invalid container ID",
            )
            subprocess.run(["docker", "rm", "-f", *listed], check=True, env=env, timeout=30)


def container_demo(root, image, client, path, pem):
    """Run the unmodified worker with a verified local image ID, no host fallback."""
    require(
        re.fullmatch("sha256:[0-9a-f]{64}", image),
        "Expected an immutable local image ID",
    )
    env = docker_env(root)
    revision = subprocess.check_output(["git", "-C", STUDIO.parent, "rev-parse", "HEAD"], text=True, timeout=5).strip()
    inspected = subprocess.check_output(
        ["docker", "image", "inspect", image],
        text=True,
        env=env,
        timeout=15,
    ).strip()
    (actual,) = json.loads(inspected)
    labels = actual["Config"]["Labels"]
    require(
        actual["Id"] == image and labels.get("org.opencontainers.image.revision") == revision,
        "CLI image does not match this revision",
    )
    name = "ci-worker-" + secrets.token_hex(12)
    env.update(
        {
            k: os.environ[k]
            for k in (
                "STUDIO_DATA_ROOT",
                "STUDIO_CONTRACT_PATH",
                "STUDIO_API_URL",
                "STUDIO_WORKER_TOKEN",
            )
        }
    )
    env.update(
        STUDIO_WORKER_NAME=name,
        STUDIO_WORKER_CONTAINER_IMAGE=image,
        STUDIO_WORKER_CONTAINER_NETWORK="none",
        STUDIO_WORKER_CONTAINER_USER="0:0",
        SSL_CERT_FILE=str(pem),
        STUDIO_WORKER_HEARTBEAT_SECONDS="1",
    )
    worker_command = [
        sys.executable,
        "-I",
        "-B",
        "-c",
        "from studio_worker.main import run; run()",
    ]
    with clean_attempts(env, name), process(*worker_command, env=env) as worker:
        deadline = time.monotonic() + 240
        while worker.poll() is None and time.monotonic() < deadline:
            state = client.get(path + "/state").raise_for_status().json()["state"]
            if state not in {"QUEUED", "DISPATCHED", "RUNNING"}:
                require(state == "COMPLETED", f"Container demo ended in {state}")
                return
            time.sleep(0.5)
        raise RuntimeError("Worker did not complete the demo")


def queue_demo(client, slug):
    project = client.post("/v1/projects", json={"name": "Demo", "slug": slug}).raise_for_status().json()
    prefix = "/v1/projects/" + project["id"]
    request = {
        "recipe_id": "ct.demo.classical",
        "parameters": {"device": "cpu"},
        "input_revisions": {},
    }
    plan = client.post(prefix + "/plans", json=request).raise_for_status().json()
    require(plan["state"] == "READY", f"Demo preflight failed: {plan.get('preflight')}")
    run = (
        client.post(
            prefix + "/runs",
            json=request | {"plan_id": plan["id"], "name": "CPU demo"},
        )
        .raise_for_status()
        .json()
    )
    run_id = run["id"]
    path = prefix + "/runs/" + run_id
    return prefix, run_id, path


def check_demo(root, origin, pem, bearer, cli, image):
    import httpx
    from studio_api.db import engine
    from studio_scheduler.main import tick

    with httpx.Client(
        base_url=origin,
        verify=ssl.create_default_context(cafile=str(pem)),
        trust_env=False,
        timeout=120,
    ) as client:
        client.headers["Authorization"] = f"Bearer {bearer}"
        prefix, run_id, path = queue_demo(client, "deployment-demo")
        output = root / "data/workspaces" / run_id / "cli-output"
        if image:
            container_demo(root, image, client, path, pem)
        else:
            with httpx.Client(
                base_url=origin,
                verify=ssl.create_default_context(cafile=str(pem)),
                trust_env=False,
                timeout=30,
            ) as worker:
                host_demo(worker, run_id, output, cli)
        tick()
        final = client.get(path).raise_for_status().json()
        digest, checkpoint = verify_receipts(output, final, image)
        query = {"run_id": run_id, "kind": "field_receipt"}
        (artifact,) = client.get(prefix + "/artifacts", params=query).raise_for_status().json()["artifacts"]
        require(
            artifact["verified"] and artifact["sha256"] == digest,
            "Unverified published field",
        )
        with engine().connect() as db:
            version, count = db.exec_driver_sql(
                "SELECT current_setting('server_version'), count(*) FROM artifacts "
                "WHERE run_id = %s AND verified AND kind = 'field_receipt' AND sha256 = %s",
                (run_id, digest),
            ).one()
        require(count == 1, "Expected one verified field in PostgreSQL")
        print(
            json.dumps(
                {
                    "postgresql": version,
                    "worker": image or "host CLI oracle",
                    "field_sha256": digest,
                    "checkpoint_sha256": checkpoint,
                    "physical_review": final["physical_review"],
                    "publication": final["publication_state"],
                }
            ),
            flush=True,
        )
        return path


def verify_receipts(output: Path, final: dict, image: str | None) -> tuple[str, str]:
    """Check the durable product against the attempt before accepting an API response."""
    attempt = final["latest_attempt"]
    require(
        (final["state"], final["publication_state"], final["physical_review"])
        == ("COMPLETED", "PUBLISHED", "UNVALIDATED")
        and final["attempt_count"] == 1
        and attempt["started_at"]
        and attempt["exit_code"] == 0,
        "Invalid publication or attempt",
    )
    if image:
        identity = attempt["process_identity"]
        require(
            identity.get("image") == image and identity.get("container"),
            "Missing container identity",
        )
    field = json.loads((output / "FIELD.json").read_bytes())
    bundle = json.loads((output / "RUN.json").read_bytes())
    digest = hashlib.sha256((output / "FIELD.json").read_bytes()).hexdigest()
    checkpoint = hashlib.sha256((output / "field/CHECKPOINT.json").read_bytes()).hexdigest()
    require(
        bundle["status"] == "COMPLETE"
        and bundle["config"]["device"] == "cpu"
        and bundle["stages"]["field"]["receipt"] == "FIELD.json"
        and field["status"] == "FIELD_READY"
        and attempt["observation"]["receipts"]["field"] == field
        and field["checkpoint_sha256"] == checkpoint
        and bundle["stages"]["field"]["sha256"] == digest,
        "Receipt chain differs",
    )
    return digest, checkpoint
