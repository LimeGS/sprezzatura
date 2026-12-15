"""Worker agent: register, claim, execute through the restricted launcher."""

from __future__ import annotations

import logging
import os
import signal
import socket
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from .launcher import RunningProcess, launch, reap_orphans

log = logging.getLogger("studio-worker")
SHUTDOWN = threading.Event()


@dataclass(frozen=True)
class WorkerConfig:
    api_url: str
    name: str
    bootstrap_token: str
    interval: float
    heartbeat: float
    claim_timeout: float
    # How long a running attempt keeps going while the API is unreachable,
    # for example during a Studio redeploy, before it pauses at a checkpoint.
    api_loss: float = 900.0

    @classmethod
    def from_env(cls) -> "WorkerConfig":
        return cls(
            api_url=os.environ.get("STUDIO_API_URL", "http://127.0.0.1:8000").rstrip("/"),
            name=os.environ.get("STUDIO_WORKER_NAME", socket.gethostname()),
            bootstrap_token=os.environ.get("STUDIO_WORKER_BOOTSTRAP_TOKEN")
            or os.environ.get("STUDIO_WORKER_TOKEN", "dev-worker-token"),
            interval=float(os.environ.get("STUDIO_WORKER_POLL_SECONDS", "1.0")),
            heartbeat=float(os.environ.get("STUDIO_WORKER_HEARTBEAT_SECONDS", "5.0")),
            claim_timeout=float(os.environ.get("STUDIO_WORKER_CLAIM_TIMEOUT", "30.0")),
            api_loss=float(os.environ.get("STUDIO_WORKER_API_LOSS_SECONDS", "900")),
        )


def _capabilities() -> dict:
    from studio_contracts.snapshot import load_contract

    from .launcher import default_policy

    return {
        "platform": sys.platform,
        "python": sys.version.split()[0],
        "hostname": socket.gethostname(),
        "executables": list(default_policy().executables),
        "cli_image": os.environ.get("STUDIO_WORKER_CONTAINER_IMAGE") or None,
        "runtime_identity": load_contract().data.get("runtime_identity"),
        "cuda": os.environ.get("STUDIO_CUDA_AVAILABLE") == "1",
        "attempt_logs": True,
    }


def register(client: httpx.Client, config: WorkerConfig) -> str:
    delay = 1.0
    while not SHUTDOWN.is_set():
        try:
            response = client.post(
                "/v1/workers/register",
                json={
                    "name": config.name,
                    "token": config.bootstrap_token,
                    "hostname": socket.gethostname(),
                    "capabilities": _capabilities(),
                },
            )
            if response.status_code == 201:
                token = response.json()["token"]
                log.info("registered as %s", config.name)
                return token
            log.warning("registration rejected: %s %s", response.status_code, response.text[:200])
        except httpx.HTTPError as error:
            log.warning("registration failed: %s", error)
        time.sleep(delay)
        delay = min(delay * 2, 30.0)
    raise SystemExit(0)


def _write_stop_file(assignment: dict) -> str:
    output = assignment.get("output_path")
    if output:
        path = Path(output) / "STOP"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("stop requested by Studio\n")
            return str(path)
        except OSError:
            pass
    fallback = Path(assignment["workspace"]) / "STOP"
    fallback.write_text("stop requested by Studio\n")
    return str(fallback)


def execute(client: httpx.Client, config: WorkerConfig, assignment: dict) -> dict:
    attempt_id = assignment["attempt_id"]
    workspace = Path(assignment["workspace"])
    argv = list(assignment["argv"])
    identity: dict = {}
    state = {"stop": False, "force": False, "failures": 0, "reason": None}
    done = threading.Event()
    stop_seen_at: list[float | None] = [None]
    killed = {"value": False}
    completed = threading.Event()

    try:
        running: RunningProcess = launch(
            argv=argv,
            env={
                **(assignment.get("env") or {}),
                "STUDIO_PROGRESS_PATH": str(workspace / "progress" / f"{attempt_id}.json"),
                "STUDIO_ATTEMPT_ID": attempt_id,
                "STUDIO_OPERATION_ID": assignment.get("operation_id", "operation"),
            },
            cwd=workspace,
            logs=Path(assignment.get("logs_path") or workspace / "logs"),
            output_path=assignment.get("output_path"),
        )
    except (OSError, ValueError) as error:
        log.error("launch refused: %s", error)
        return {
            "exit_code": None,
            "killed": False,
            "process_identity": {},
            "launcher_error": f"{type(error).__name__}: {error}",
        }

    identity = running.identity()
    from .telemetry import ResourceSampler

    sampler = ResourceSampler({}, workspace)  # resolved off the main thread: docker inspect may stall
    telemetry: dict = {}
    log.info("attempt %s started container=%s pid=%s", attempt_id, identity.get("container"), identity["pid"])

    def sample_resources() -> None:
        nonlocal telemetry
        while not done.is_set():
            try:
                sampler.identity = getattr(running, "telemetry_identity", running.identity)()
                telemetry = sampler.sample()
            except Exception:
                log.warning("resource sample unavailable", exc_info=True)
            if done.wait(config.heartbeat):
                break

    def request_stop(reason: str) -> None:
        if not state["stop"]:
            state["reason"] = reason
        state["stop"] = True

    def heartbeat() -> None:
        # An unreachable API never kills the job: a redeploy or a network
        # blip must not cost hours of solver work. After api_loss seconds the
        # job pauses at its next checkpoint, which keeps it resumable. An
        # API that answers that the attempt is closed gets the same
        # cooperative pause at once.
        lost_since: float | None = None
        while not done.is_set():
            try:
                response = client.post(
                    f"/v1/workers/attempts/{attempt_id}/heartbeat",
                    json={
                        "process_identity": running.identity(),
                        "telemetry": telemetry,
                        "fencing_token": assignment.get("fencing_token"),
                    },
                )
                if response.status_code in {404, 409}:
                    log.error("attempt closed by the API (%s); pausing at the next checkpoint", response.text[:200])
                    request_stop("attempt_closed")
                elif response.status_code != 200:
                    raise httpx.HTTPError(f"heartbeat {response.status_code}")
                else:
                    data = response.json()
                    if lost_since is not None:
                        log.info("API reachable again after %.0f s", time.monotonic() - lost_since)
                    lost_since = None
                    if data.get("force_kill"):
                        state["force"] = True
                        state["reason"] = state["reason"] or "force_kill"
                    elif data.get("stop"):
                        request_stop("user")
            except (httpx.HTTPError, ValueError) as error:
                now = time.monotonic()
                if lost_since is None:
                    lost_since = now
                    log.warning("heartbeat failed (%s); the job keeps running", error)
                if now - lost_since >= config.api_loss and not state["stop"]:
                    log.error("API unreachable for %.0f s; pausing at the next checkpoint", now - lost_since)
                    request_stop("api_lost")
            if done.wait(config.heartbeat):
                break

    beat = threading.Thread(target=heartbeat, name=f"heartbeat-{attempt_id}", daemon=True)
    # A stalled filesystem/GPU probe must never block heartbeats or operator controls.
    threading.Thread(target=sample_resources, name=f"resources-{attempt_id}", daemon=True).start()
    beat.start()
    try:
        while running.process.poll() is None:
            if SHUTDOWN.is_set() and not state["stop"]:
                # A worker shutdown pauses the job like a user stop. The
                # grace period below still ends with SIGTERM, then SIGKILL.
                request_stop("worker_shutdown")
            if state["force"] and not killed["value"]:
                running.signal_group(signal.SIGKILL)
                killed["value"] = True
            elif state["stop"]:
                if stop_seen_at[0] is None:
                    stop_seen_at[0] = time.monotonic()
                    path = _write_stop_file(assignment)
                    log.info("cooperative stop requested via %s", path)
                elapsed = time.monotonic() - stop_seen_at[0]
                grace = float(assignment.get("stop_grace_seconds", 120))
                kill_after = float(assignment.get("kill_after_seconds", 30))
                if elapsed > grace + kill_after:
                    running.signal_group(signal.SIGKILL)
                    killed["value"] = True
                elif elapsed > grace:
                    running.signal_group(signal.SIGTERM)
            time.sleep(0.25)
        exit_code = running.wait(timeout=30)
    except BaseException:
        running.signal_group(signal.SIGKILL)
        running.wait(timeout=10)
        raise
    finally:
        completed.set()
        done.set()
        beat.join(timeout=5)

    return {
        "exit_code": exit_code,
        "killed": bool(killed["value"]),
        "stop_requested": bool(state["stop"]),
        "stop_reason": state["reason"],
        "process_identity": {**running.identity(), "finished_at": time.time()},
        "fencing_token": assignment.get("fencing_token"),
        "telemetry": telemetry,
    }


def complete(client: httpx.Client, attempt_id: str, payload: dict, patience: float = 900.0) -> None:
    """Report the result, retrying while the API is unreachable for up to patience seconds."""
    deadline = time.monotonic() + patience
    delay = 0.0
    while True:
        if delay:
            time.sleep(delay)
        try:
            response = client.post(f"/v1/workers/attempts/{attempt_id}/complete", json=payload)
            if response.status_code == 200:
                log.info("attempt %s completed: %s", attempt_id, response.json())
                return
            if response.status_code in {401, 404, 409}:
                log.error("completion rejected: %s %s", response.status_code, response.text[:300])
                return
            log.warning("completion failed: %s %s", response.status_code, response.text[:200])
        except httpx.HTTPError as error:
            log.warning("completion failed: %s", error)
        if time.monotonic() >= deadline:
            break
        delay = min(max(delay * 2, 1.0), 30.0, max(deadline - time.monotonic(), 0.0))
    log.error("could not report completion for %s", attempt_id)


def run_agent(config: WorkerConfig | None = None) -> None:
    config = config or WorkerConfig.from_env()
    # Load SSL_CERT_FILE or SSL_CERT_DIR without sending worker credentials through ambient proxies.
    tls = httpx.create_ssl_context(trust_env=True)
    client = httpx.Client(base_url=config.api_url, timeout=config.claim_timeout, verify=tls, trust_env=False)
    os.environ.setdefault("STUDIO_WORKER_NAME", config.name)
    orphans = reap_orphans()
    if orphans:
        log.warning("killed %d attempt container(s) left by a previous worker run", len(orphans))
    token = register(client, config)
    client.headers["X-Worker-Token"] = token
    log.info("worker loop started", extra={"api": config.api_url})
    while not SHUTDOWN.is_set():
        try:
            # A bounded source hash may exceed the ordinary HTTP read timeout.
            # shortcut: claims wait for the server; add cancellable admission if bounded shutdown is required.
            response = client.post("/v1/workers/claim", timeout=httpx.Timeout(config.claim_timeout, read=None))
            if response.status_code == 401:
                token = register(client, config)
                client.headers["X-Worker-Token"] = token
                continue
            response.raise_for_status()
            assignment = (response.json() or {}).get("assignment")
        except httpx.HTTPError as error:
            log.warning("claim failed: %s", error)
            time.sleep(min(config.interval * 2, 10.0))
            continue
        if not assignment:
            time.sleep(config.interval)
            continue
        payload = execute(client, config, assignment)
        complete(client, assignment["attempt_id"], payload, config.api_loss)
        if SHUTDOWN.is_set():
            break
    client.close()


def _stop(_signum, _frame):
    SHUTDOWN.set()


def main() -> None:
    logging.basicConfig(level=os.environ.get("STUDIO_LOG_LEVEL", "INFO"))
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    run_agent()
    log.info("worker stopped")


def run() -> None:
    main()
