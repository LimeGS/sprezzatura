"""Targeted coverage for studio_worker, studio_scheduler, and studio_preview."""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

# ---------------------------------------------------------------------------
# studio_worker.main
# ---------------------------------------------------------------------------


def test_worker_capabilities_and_stop_signal(monkeypatch):
    from studio_worker import main as worker_main

    monkeypatch.setenv("STUDIO_CUDA_AVAILABLE", "1")
    monkeypatch.setenv("STUDIO_WORKER_CONTAINER_IMAGE", "wf-cli@sha256:" + "a" * 64)
    caps = worker_main._capabilities()
    assert caps["cuda"] is True
    assert caps["attempt_logs"] is True
    assert caps["cli_image"] == "wf-cli@sha256:" + "a" * 64
    assert caps["platform"] == sys.platform
    assert isinstance(caps["executables"], list)

    shutdown = threading.Event()
    monkeypatch.setattr(worker_main, "SHUTDOWN", shutdown)
    worker_main._stop(signal.SIGTERM, None)
    assert shutdown.is_set()


def test_worker_register_retries_then_succeeds_and_honors_shutdown(monkeypatch):
    from studio_worker import main as worker_main

    shutdown = threading.Event()
    monkeypatch.setattr(worker_main, "SHUTDOWN", shutdown)
    sleeps: list[float] = []
    monkeypatch.setattr(worker_main.time, "sleep", sleeps.append)

    calls = {"n": 0}

    class FakeClient:
        def post(self, path, json):
            assert path == "/v1/workers/register"
            assert json["name"] == "w1"
            calls["n"] += 1
            if calls["n"] == 1:
                raise httpx.ConnectError("refused")
            if calls["n"] == 2:
                return SimpleNamespace(status_code=503, text="unavailable")
            return SimpleNamespace(status_code=201, json=lambda: {"token": "tok-abc"}, text="ok")

    cfg = worker_main.WorkerConfig(
        api_url="http://127.0.0.1:8000",
        name="w1",
        bootstrap_token="boot",
        interval=0.01,
        heartbeat=0.01,
        claim_timeout=1.0,
    )
    assert worker_main.register(FakeClient(), cfg) == "tok-abc"
    assert sleeps == [1.0, 2.0]

    shutdown.set()
    with pytest.raises(SystemExit) as exc:
        worker_main.register(FakeClient(), cfg)
    assert exc.value.code == 0


def test_write_stop_file_uses_output_path_and_falls_back(tmp_path):
    from studio_worker import main as worker_main

    workspace = tmp_path / "ws"
    workspace.mkdir()
    output = tmp_path / "out"
    written = worker_main._write_stop_file({"workspace": str(workspace), "output_path": str(output)})
    assert Path(written) == output / "STOP"
    assert (output / "STOP").read_text() == "stop requested by Studio\n"

    # When output_path cannot be created as a directory (it's a regular file), fall back to workspace.
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("file")
    fallback = worker_main._write_stop_file({"workspace": str(workspace), "output_path": str(blocker)})
    assert Path(fallback) == workspace / "STOP"
    assert (workspace / "STOP").read_text() == "stop requested by Studio\n"

    # Without output_path, write directly in workspace.
    ws2 = tmp_path / "ws2"
    ws2.mkdir()
    direct = worker_main._write_stop_file({"workspace": str(ws2)})
    assert Path(direct) == ws2 / "STOP"


def test_execute_launch_refusal_returns_launcher_error(tmp_path, monkeypatch):
    from studio_worker import main as worker_main

    cfg = worker_main.WorkerConfig("http://127.0.0.1:8000", "w", "b", 0.01, 0.01, 1.0)
    assignment = {"attempt_id": "a-err", "workspace": str(tmp_path), "argv": ["winding-field", "status"]}

    monkeypatch.setattr(worker_main, "launch", lambda **kwargs: (_ for _ in ()).throw(ValueError("bad cli")))
    result = worker_main.execute(SimpleNamespace(), cfg, assignment)
    assert result["exit_code"] is None
    assert result["killed"] is False
    assert result["process_identity"] == {}
    assert result["launcher_error"] == "ValueError: bad cli"

    monkeypatch.setattr(worker_main, "launch", lambda **kwargs: (_ for _ in ()).throw(OSError("no binary")))
    result2 = worker_main.execute(SimpleNamespace(), cfg, assignment)
    assert result2["launcher_error"] == "OSError: no binary"


def test_execute_heartbeat_attempt_closed_and_grace_escalation_and_sampler_error(tmp_path, monkeypatch):
    from studio_worker import main as worker_main
    from studio_worker import telemetry

    shutdown = threading.Event()
    monkeypatch.setattr(worker_main, "SHUTDOWN", shutdown)

    signals_sent: list[int] = []
    exited = threading.Event()
    sampled = threading.Event()

    def failing_sample(self):
        sampled.set()
        raise RuntimeError("proc unavailable")

    class FakeRunning:
        process = SimpleNamespace(poll=lambda: -9 if exited.is_set() else None)

        def identity(self):
            return {"pid": 4242, "container": "studio-attempt-a1"}

        def telemetry_identity(self):
            return {"pid": 4242}

        def signal_group(self, sig):
            signals_sent.append(sig)
            if sig == signal.SIGKILL:
                exited.set()

        def wait(self, timeout=None):
            return -9

    class Client:
        def post(self, path, json):
            assert path == "/v1/workers/attempts/a1/heartbeat"
            return SimpleNamespace(status_code=409, text="closed")

    monkeypatch.setattr(telemetry.ResourceSampler, "sample", failing_sample)
    monkeypatch.setattr(worker_main, "launch", lambda **kwargs: FakeRunning())

    cfg = worker_main.WorkerConfig("http://127.0.0.1:8000", "w", "b", 0.01, 0.005, 1.0, api_loss=10.0)
    assignment = {
        "attempt_id": "a1",
        "workspace": str(tmp_path),
        "output_path": str(tmp_path / "out"),
        "argv": ["winding-field", "status"],
        "fencing_token": "fence-1",
        "stop_grace_seconds": 0.01,
        "kill_after_seconds": 0.01,
    }
    # Speed up the main poll loop sleep while keeping monotonic clock advancing.
    real_sleep = time.sleep
    monkeypatch.setattr(worker_main.time, "sleep", lambda _s: real_sleep(0.005))

    result = worker_main.execute(Client(), cfg, assignment)
    assert sampled.is_set()
    assert (tmp_path / "out" / "STOP").is_file()
    assert signal.SIGTERM in signals_sent
    assert signal.SIGKILL in signals_sent
    assert result["killed"] is True
    assert result["stop_requested"] is True
    assert result["stop_reason"] == "attempt_closed"
    assert result["fencing_token"] == "fence-1"


def test_execute_heartbeat_recovery_and_user_stop(tmp_path, monkeypatch):
    from studio_worker import main as worker_main
    from studio_worker import telemetry

    shutdown = threading.Event()
    monkeypatch.setattr(worker_main, "SHUTDOWN", shutdown)
    monkeypatch.setattr(telemetry.ResourceSampler, "sample", lambda self: {"rss_bytes": 123})

    exited = threading.Event()
    step = {"n": 0}

    class FakeRunning:
        def __init__(self):
            self.process = SimpleNamespace(poll=self._poll)

        def _poll(self):
            if (tmp_path / "STOP").is_file():
                exited.set()
            return 0 if exited.is_set() else None

        def identity(self):
            return {"pid": 111}

        def signal_group(self, sig):
            raise AssertionError(f"Unexpected signal {sig}")

        def wait(self, timeout=None):
            return 0

    class Client:
        def post(self, path, json):
            step["n"] += 1
            if step["n"] == 1:
                return SimpleNamespace(status_code=500, text="err")
            if step["n"] == 2:
                raise httpx.ConnectError("blip")
            if step["n"] == 3:
                return SimpleNamespace(status_code=200, json=lambda: {})
            return SimpleNamespace(status_code=200, json=lambda: {"stop": True})

    monkeypatch.setattr(worker_main, "launch", lambda **kwargs: FakeRunning())
    real_sleep = time.sleep
    monkeypatch.setattr(worker_main.time, "sleep", lambda _s: real_sleep(0.005))

    cfg = worker_main.WorkerConfig("http://127.0.0.1:8000", "w", "b", 0.01, 0.005, 1.0, api_loss=60.0)
    result = worker_main.execute(
        Client(),
        cfg,
        {"attempt_id": "a2", "workspace": str(tmp_path), "argv": ["winding-field", "status"]},
    )
    assert result["exit_code"] == 0
    assert result["killed"] is False
    assert result["stop_requested"] is True
    assert result["stop_reason"] == "user"
    assert step["n"] >= 4


def test_execute_api_loss_worker_shutdown_and_base_exception(tmp_path, monkeypatch):
    from studio_worker import main as worker_main
    from studio_worker import telemetry

    monkeypatch.setattr(telemetry.ResourceSampler, "sample", lambda self: {})
    real_sleep = time.sleep
    monkeypatch.setattr(worker_main.time, "sleep", lambda _s: real_sleep(0.005))

    # 1) API unreachable beyond api_loss -> cooperative pause with reason "api_lost"
    shutdown = threading.Event()
    monkeypatch.setattr(worker_main, "SHUTDOWN", shutdown)

    ws1 = tmp_path / "ws1"
    ws1.mkdir()

    class StopOnFileRunning:
        def __init__(self, folder: Path):
            self.folder = folder
            self.process = SimpleNamespace(poll=lambda: 0 if (self.folder / "STOP").is_file() else None)

        def identity(self):
            return {"pid": 222}

        def signal_group(self, sig):
            pass

        def wait(self, timeout=None):
            return 0

    class FailingClient:
        def post(self, path, json):
            raise httpx.ConnectError("offline")

    monkeypatch.setattr(worker_main, "launch", lambda **kwargs: StopOnFileRunning(ws1))
    cfg = worker_main.WorkerConfig("http://127.0.0.1:8000", "w", "b", 0.01, 0.005, 1.0, api_loss=0.0)
    res_loss = worker_main.execute(
        FailingClient(), cfg, {"attempt_id": "a-loss", "workspace": str(ws1), "argv": ["winding-field", "status"]}
    )
    assert res_loss["stop_requested"] is True
    assert res_loss["stop_reason"] == "api_lost"

    # 2) SHUTDOWN set during execution -> cooperative pause with reason "worker_shutdown"
    ws2 = tmp_path / "ws2"
    ws2.mkdir()
    shutdown.set()

    class OkClient:
        def post(self, path, json):
            return SimpleNamespace(status_code=200, json=lambda: {})

    monkeypatch.setattr(worker_main, "launch", lambda **kwargs: StopOnFileRunning(ws2))
    res_sd = worker_main.execute(
        OkClient(), cfg, {"attempt_id": "a-sd", "workspace": str(ws2), "argv": ["winding-field", "status"]}
    )
    assert res_sd["stop_requested"] is True
    assert res_sd["stop_reason"] == "worker_shutdown"

    # 3) BaseException inside loop sends SIGKILL, waits, and re-raises
    shutdown.clear()
    ws3 = tmp_path / "ws3"
    ws3.mkdir()
    events: list[str] = []

    class BoomRunning:
        process = SimpleNamespace(poll=lambda: (_ for _ in ()).throw(KeyboardInterrupt("ctrl-c")))

        def identity(self):
            return {"pid": 333}

        def signal_group(self, sig):
            events.append(f"sig:{sig}")

        def wait(self, timeout=None):
            events.append(f"wait:{timeout}")
            return -9

    monkeypatch.setattr(worker_main, "launch", lambda **kwargs: BoomRunning())
    with pytest.raises(KeyboardInterrupt):
        worker_main.execute(
            OkClient(), cfg, {"attempt_id": "a-boom", "workspace": str(ws3), "argv": ["winding-field", "status"]}
        )
    assert f"sig:{signal.SIGKILL}" in events
    assert "wait:10" in events


def test_complete_terminal_retry_and_patience_exhaustion(monkeypatch):
    from studio_worker import main as worker_main

    sleeps: list[float] = []
    monkeypatch.setattr(worker_main.time, "sleep", sleeps.append)

    # Terminal 409 returns immediately without retrying.
    calls = {"n": 0}

    class TerminalClient:
        def post(self, path, json):
            calls["n"] += 1
            return SimpleNamespace(status_code=409, text="already closed")

    worker_main.complete(TerminalClient(), "a1", {"exit_code": 0}, patience=60.0)
    assert calls["n"] == 1
    assert sleeps == []

    # Transient 500 -> HTTPError -> 200 succeeds after sleeping.
    seq = {"n": 0}

    class RetryClient:
        def post(self, path, json):
            seq["n"] += 1
            if seq["n"] == 1:
                return SimpleNamespace(status_code=500, text="boom")
            if seq["n"] == 2:
                raise httpx.ReadTimeout("timeout")
            return SimpleNamespace(status_code=200, json=lambda: {"ok": True}, text="ok")

    worker_main.complete(RetryClient(), "a2", {"exit_code": 0}, patience=60.0)
    assert seq["n"] == 3
    assert len(sleeps) == 2

    # Patience exhausted gives up cleanly.
    ticks = iter([0.0, 0.5, 1.5, 2.0])
    monkeypatch.setattr(worker_main.time, "monotonic", lambda: next(ticks))

    class AlwaysFailClient:
        def __init__(self):
            self.count = 0

        def post(self, path, json):
            self.count += 1
            return SimpleNamespace(status_code=503, text="down")

    failing = AlwaysFailClient()
    worker_main.complete(failing, "a3", {"exit_code": 0}, patience=1.0)
    assert failing.count == 2


def test_run_agent_reaps_orphans_reregisters_on_401_handles_errors_and_idle(monkeypatch):
    from studio_worker import main as worker_main

    shutdown = threading.Event()
    monkeypatch.setattr(worker_main, "SHUTDOWN", shutdown)
    sleeps: list[float] = []
    monkeypatch.setattr(worker_main.time, "sleep", sleeps.append)
    monkeypatch.setattr(worker_main, "reap_orphans", lambda: ["orphan-1"])

    reg_tokens = iter(["tok-1", "tok-2"])
    monkeypatch.setattr(worker_main, "register", lambda client, cfg: next(reg_tokens))

    executed: list[str] = []
    completed: list[str] = []

    def fake_execute(client, cfg, assignment):
        executed.append(assignment["attempt_id"])
        shutdown.set()
        return {"exit_code": 0}

    monkeypatch.setattr(worker_main, "execute", fake_execute)
    monkeypatch.setattr(worker_main, "complete", lambda client, aid, payload, patience: completed.append(aid))

    step = {"n": 0}
    closed = {"flag": False}

    class FakeClient:
        def __init__(self, **kwargs):
            self.headers: dict[str, str] = {}

        def post(self, path, **kwargs):
            assert path == "/v1/workers/claim"
            step["n"] += 1
            if step["n"] == 1:
                assert self.headers["X-Worker-Token"] == "tok-1"
                return SimpleNamespace(status_code=401)
            if step["n"] == 2:
                assert self.headers["X-Worker-Token"] == "tok-2"
                raise httpx.ConnectError("transient")
            if step["n"] == 3:
                return SimpleNamespace(
                    status_code=200, raise_for_status=lambda: None, json=lambda: {"assignment": None}
                )
            return SimpleNamespace(
                status_code=200,
                raise_for_status=lambda: None,
                json=lambda: {"assignment": {"attempt_id": "job-1"}},
            )

        def close(self):
            closed["flag"] = True

    monkeypatch.setattr(worker_main.httpx, "Client", FakeClient)
    cfg = worker_main.WorkerConfig("http://127.0.0.1:8000", "agent-test", "boot", 0.05, 1.0, 5.0)
    worker_main.run_agent(cfg)
    assert executed == ["job-1"]
    assert completed == ["job-1"]
    assert closed["flag"] is True
    assert sleeps == [0.1, 0.05]


def test_worker_main_and_run_wire_signals(monkeypatch):
    from studio_worker import main as worker_main

    registered: list[int] = []
    ran = {"count": 0}
    monkeypatch.setattr(worker_main.logging, "basicConfig", lambda **kwargs: None)
    monkeypatch.setattr(worker_main.signal, "signal", lambda sig, fn: registered.append(sig))
    monkeypatch.setattr(worker_main, "run_agent", lambda: ran.__setitem__("count", ran["count"] + 1))

    worker_main.run()
    assert registered == [signal.SIGTERM, signal.SIGINT]
    assert ran["count"] == 1


# ---------------------------------------------------------------------------
# studio_worker.launcher
# ---------------------------------------------------------------------------


def test_launcher_policy_validation_safe_env_and_mounts(monkeypatch):
    from studio_worker import launcher

    monkeypatch.setattr(launcher, "docker_binary", lambda: "")
    assert launcher.default_policy().executables == ()
    monkeypatch.setattr(launcher, "docker_binary", lambda: sys.executable)
    assert launcher.default_policy().executables == (str(Path(sys.executable).resolve()),)

    for bad_argv in (
        [],
        "not-a-list",
        ["winding-field"] * (launcher.MAX_ARGV + 1),
        ["winding-field", "bad\x00arg"],
        ["winding-field", "bad\narg"],
        ["winding-field", "a" * (launcher.MAX_ARG_BYTES + 1)],
        ["winding-field", 123],
    ):
        with pytest.raises(ValueError):
            launcher.validate_cli_argv(bad_argv)  # type: ignore[arg-type]

    policy = launcher.LauncherPolicy(executables=(str(Path(sys.executable).resolve()),))
    with pytest.raises(ValueError, match="empty argv"):
        launcher.validate_argv([], policy)
    with pytest.raises(ValueError, match="not allowlisted"):
        launcher.validate_argv(["/nonexistent/binary"], policy)

    # Defense-in-depth: FORBIDDEN_ENV_PREFIXES are rejected even if a prefix appears in SAFE_ENV.
    monkeypatch.setattr(launcher, "SAFE_ENV", (*launcher.SAFE_ENV, "STUDIO_SECRET_TEST"))
    env = launcher.safe_env({"STUDIO_SECRET_TEST": "leak", "IGNORED_KEY": "x", "LANG": "C"})
    assert "STUDIO_SECRET_TEST" not in env
    assert "IGNORED_KEY" not in env
    assert env["LANG"] == "C"

    with pytest.raises(ValueError, match="invalid container mount mode"):
        launcher._configured_mounts({"STUDIO_WORKER_CONTAINER_MOUNTS": "/tmp/a:rx"})


def test_containerize_expected_cli_id_native_inputs_and_dedicated_module(tmp_path, monkeypatch):
    from studio_contracts import snapshot as contract_snapshot
    from studio_worker import launcher

    image = "wf-cli@sha256:" + "a" * 64
    valid_id = "sha256:" + "b" * 64
    base_env = {
        "STUDIO_WORKER_CONTAINER_IMAGE": image,
        "STUDIO_OPERATION_ID": "wf.field",
        "STUDIO_ATTEMPT_ID": "att-1",
        "STUDIO_WORKER_NAME": "w1",
    }

    # Expected CLI ID mismatch fails closed.
    monkeypatch.setattr(
        launcher,
        "_docker",
        lambda *args, timeout=15: SimpleNamespace(returncode=0, stdout="sha256:" + "c" * 64),
    )
    with pytest.raises(launcher.RuntimeImageRequired, match="image ID differs"):
        launcher.containerize(["winding-field", "status"], {**base_env, "STUDIO_EXPECTED_CLI_ID": valid_id}, tmp_path)

    # Matching CLI ID pins the image argument to expected_id.
    monkeypatch.setattr(
        launcher,
        "_docker",
        lambda *args, timeout=15: SimpleNamespace(returncode=0, stdout=valid_id + "\n"),
    )
    cmd = launcher.containerize(["winding-field", "status"], {**base_env, "STUDIO_EXPECTED_CLI_ID": valid_id}, tmp_path)
    assert valid_id in cmd

    # Dedicated CLI module uses python -I -m <module> entrypoint.
    mod_cmd = launcher.containerize(
        ["python", "-m", "winding_field.tifxyz_build", "--help"],
        {**base_env, "STUDIO_OPERATION_ID": "wf.tifxyz_build"},
        tmp_path,
    )
    assert mod_cmd[mod_cmd.index("--entrypoint") + 1 :] == [
        "/opt/winding-field/bin/python",
        image,
        "-I",
        "-m",
        "winding_field.tifxyz_build",
        "--help",
    ]

    # Native prepared launch validation on inputs JSON and input file paths.
    cwd = (tmp_path / "work").resolve()
    cwd.mkdir()
    out = cwd / "cli-output"
    target = tmp_path / "target.npy"
    weights = tmp_path / "weights.npy"
    observed = tmp_path / "observed.npy"
    constraints = tmp_path / "constraints.npz"
    for p in (target, weights, observed, constraints):
        p.write_bytes(b"data")

    fake_identity = {
        "image_id": valid_id,
        "variant": "cuda",
        "sdk_inventory_sha256": "d" * 64,
        "native_verifier_sha256": "f" * 64,
        "native": {"status": "PASS", "revision": "r1", "native_sources": [], "sdk_sha256": "e" * 64},
        "verifiers": {"verify_runtime.py": "f" * 64},
    }
    monkeypatch.setattr(
        contract_snapshot,
        "load_contract",
        lambda: SimpleNamespace(data={"runtime_identity": fake_identity}),
    )
    native_argv = [
        "winding-field",
        "prepared",
        "build",
        "--engine",
        "native",
        "--config",
        str(cwd / "surface-run.json"),
        "--output",
        str(out),
    ]
    # Native prepared launch without STUDIO_NATIVE_INPUTS fails closed.
    with pytest.raises(launcher.RuntimeImageRequired, match="registered inputs"):
        launcher.containerize(native_argv, base_env, cwd, output_path=str(out))
    native_env = {
        **base_env,
        "STUDIO_EXPECTED_CLI_ID": valid_id,
        "STUDIO_NATIVE_CONFIG_SHA256": "1" * 64,
    }
    # Invalid native inputs mapping (missing required key).
    with pytest.raises(ValueError, match="Invalid native inputs"):
        launcher.containerize(
            native_argv,
            {**native_env, "STUDIO_NATIVE_INPUTS": json.dumps({"target": str(target)})},
            cwd,
            output_path=str(out),
        )
    # Invalid native input path (non-existent file).
    with pytest.raises(ValueError, match="Invalid native input path"):
        launcher.containerize(
            native_argv,
            {
                **native_env,
                "STUDIO_NATIVE_INPUTS": json.dumps(
                    {"target": str(target), "weights": str(weights), "observed": str(tmp_path / "missing.npy")}
                ),
            },
            cwd,
            output_path=str(out),
        )
    # Valid native inputs including optional constraints.npz.
    ok_native = launcher.containerize(
        native_argv,
        {
            **native_env,
            "STUDIO_NATIVE_INPUTS": json.dumps(
                {
                    "target": str(target),
                    "weights": str(weights),
                    "observed": str(observed),
                    "constraints": str(constraints),
                }
            ),
        },
        cwd,
        output_path=str(out),
    )
    assert f"{constraints}:/studio-prepared/constraints.npz:ro" in ok_native
    assert launcher.NATIVE_EXEC in ok_native


def test_start_token_fallbacks_and_running_process_and_reap_and_launch_errors(tmp_path, monkeypatch):
    from studio_worker import launcher

    # _start_token fallback to `ps` when /proc/{pid}/stat raises OSError or does not exist,
    # and returns "" when `ps` also fails.
    orig_read_text = Path.read_text

    def fail_proc_stat(self, *args, **kwargs):
        if str(self) == f"/proc/{os.getpid()}/stat":
            raise OSError("unreadable stat")
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(
        launcher.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout="Mon Jan 1 00:00:00 2026\n"),
    )
    with monkeypatch.context() as mp:
        mp.setattr(Path, "read_text", fail_proc_stat)
        assert launcher._start_token(os.getpid()) == "Mon Jan 1 00:00:00 2026"
    assert launcher._start_token(999_999_999) == "Mon Jan 1 00:00:00 2026"
    monkeypatch.setattr(
        launcher.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("no ps")),
    )
    assert launcher._start_token(999_999_999) == ""

    # RunningProcess without container: wait() closes streams even if close() raises OSError;
    # signal_group() ignores ProcessLookupError; telemetry_identity() falls back to identity().
    closed: list[str] = []

    class BadStream:
        def close(self):
            closed.append("bad")
            raise OSError("already closed")

    class GoodStream:
        def close(self):
            closed.append("good")

    class DummyProc:
        pid = os.getpid()
        stdout = BadStream()
        stderr = GoodStream()

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    rp_host = launcher.RunningProcess(DummyProc(), tmp_path, ["docker", "run"])  # type: ignore[arg-type]
    assert rp_host.container_identity() == {}
    assert rp_host.telemetry_identity()["pid"] == os.getpid()
    monkeypatch.setattr(launcher.os, "killpg", lambda pgid, sig: (_ for _ in ()).throw(ProcessLookupError()))
    rp_host.signal_group(signal.SIGTERM)
    assert rp_host.wait(timeout=1) == 0
    assert closed == ["bad", "good"]

    # RunningProcess with container: inspect failure -> telemetry_identity returns {-1, -1}.
    rp_ctr = launcher.RunningProcess(
        DummyProc(),  # type: ignore[arg-type]
        tmp_path,
        ["docker", "run"],
        container="studio-attempt-x",
        image="img",
    )
    monkeypatch.setattr(
        launcher,
        "_docker",
        lambda *args, timeout=15: (_ for _ in ()).throw(subprocess.SubprocessError("docker down")),
    )
    assert rp_ctr.container_identity() == {}
    assert rp_ctr.telemetry_identity() == {"pid": -1, "pgid": -1}
    rp_ctr.signal_group(signal.SIGTERM)  # SubprocessError caught

    # Inspect success with real pid populates container_identity, caches it, and feeds telemetry_identity.
    inspect_calls = {"n": 0}

    def fake_inspect(*args, timeout=15):
        inspect_calls["n"] += 1
        return SimpleNamespace(returncode=0, stdout=f"cid-1 {os.getpid()} sha256:img\n")

    monkeypatch.setattr(launcher, "_docker", fake_inspect)
    cid_info = rp_ctr.container_identity()
    assert cid_info["container_id"] == "cid-1"
    assert cid_info["container_pid"] == os.getpid()
    assert rp_ctr.container_identity() == cid_info
    assert inspect_calls["n"] == 1
    tel = rp_ctr.telemetry_identity()
    assert tel["pid"] == os.getpid() and tel["pgid"] == -1

    # Inspect with non-existent positive PID exercises OSError on /proc/{pid}/cgroup.
    rp_ctr2 = launcher.RunningProcess(DummyProc(), tmp_path, ["docker"], container="c2", image="img")  # type: ignore[arg-type]
    monkeypatch.setattr(
        launcher,
        "_docker",
        lambda *args, timeout=15: SimpleNamespace(returncode=0, stdout="cid-2 999999999 sha256:img\n"),
    )
    assert rp_ctr2.container_identity()["cgroup"] == ""

    # reap_orphans returns [] on missing image or docker subprocess error.
    assert launcher.reap_orphans({}) == []
    monkeypatch.setattr(launcher, "docker_binary", lambda: "/usr/bin/docker")
    monkeypatch.setattr(
        launcher,
        "_docker",
        lambda *args, timeout=15: (_ for _ in ()).throw(subprocess.SubprocessError("timeout")),
    )
    assert launcher.reap_orphans({"STUDIO_WORKER_CONTAINER_IMAGE": "img"}) == []

    # launch() closes log files when Popen fails.
    monkeypatch.setattr(launcher, "default_policy", lambda: launcher.LauncherPolicy(("/usr/bin/docker",)))
    monkeypatch.setattr(launcher.shutil, "which", lambda name: "/usr/bin/docker" if name == "docker" else None)
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *a, **kw: (_ for _ in ()).throw(OSError("spawn fail")))
    with pytest.raises(OSError, match="spawn fail"):
        launcher.launch(
            argv=["winding-field", "status"],
            env={"STUDIO_WORKER_CONTAINER_IMAGE": "wf-cli@sha256:" + "a" * 64},
            cwd=tmp_path / "cwd",
            logs=tmp_path / "logs",
        )


# ---------------------------------------------------------------------------
# studio_worker.telemetry
# ---------------------------------------------------------------------------


def test_telemetry_edge_cases_cpu_percent_and_gpu_sampling(tmp_path, monkeypatch):
    from studio_worker import launcher, telemetry

    proc = tmp_path / "proc"
    proc.mkdir()
    (proc / "cpuinfo").write_text("not a pid")
    bad_pid = proc / "103"
    bad_pid.mkdir()
    (bad_pid / "stat").write_text("corrupt")

    good_pid = proc / "101"
    good_pid.mkdir()

    def write_stat(utime: int, stime: int):
        fields = ["S", "1", "101"] + ["0"] * 19
        fields[11] = str(utime)
        fields[12] = str(stime)
        fields[19] = "555"
        fields[21] = "8"
        (good_pid / "stat").write_text("101 (solver) " + " ".join(fields))

    write_stat(100, 50)
    # Missing workspace exercises disk_usage OSError handling; wrong start_token returns early.
    mismatch = telemetry.ResourceSampler(
        {"pid": 101, "pgid": 101, "start_token": "proc-start=wrong"},
        tmp_path / "nonexistent-workspace",
        proc_root=proc,
    )
    res_mismatch = mismatch.sample()
    assert "disk_free_bytes" not in res_mismatch
    assert res_mismatch["process_metrics_available"] is False

    # Valid start_token samples twice with advancing ticks -> cpu_percent computed.
    sampler = telemetry.ResourceSampler(
        {"pid": 101, "pgid": 101, "start_token": "proc-start=555"},
        tmp_path,
        proc_root=proc,
    )
    first = sampler.sample()
    assert first["process_metrics_available"] is True
    assert first["process_count"] == 1
    assert "cpu_percent" not in first

    write_stat(200, 100)
    second = sampler.sample()
    assert second["cpu_percent"] > 0

    # Real /proc + mocked nvidia-smi exercises GPU metrics success and error recovery.
    pid = os.getpid()
    pgid = os.getpgid(pid)
    token = launcher._start_token(pid)
    assert token.startswith("proc-start=")

    monkeypatch.setattr(telemetry.shutil, "which", lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)

    def fake_nvidia_smi(cmd, **kwargs):
        if "--query-compute-apps=pid,used_gpu_memory" in cmd:
            return SimpleNamespace(returncode=0, stdout=f"{pid}, 256\n999999, 512\n")
        return SimpleNamespace(returncode=0, stdout="18\n74\n")

    monkeypatch.setattr(telemetry.subprocess, "run", fake_nvidia_smi)
    gpu_sampler = telemetry.ResourceSampler(
        {"pid": pid, "pgid": pgid, "start_token": token},
        tmp_path,
        proc_root=Path("/proc"),
    )
    gpu_res = gpu_sampler.sample()
    assert gpu_res["gpu_metrics_available"] is True
    assert gpu_res["gpu_memory_bytes"] == 256 * (1 << 20)
    assert gpu_res["host_gpu_max_utilization_percent"] == 74.0

    # Force re-query and simulate nvidia-smi failure.
    gpu_sampler.gpu_at = 0.0
    monkeypatch.setattr(
        telemetry.subprocess,
        "run",
        lambda *a, **kw: (_ for _ in ()).throw(subprocess.SubprocessError("smi failed")),
    )
    gpu_err = gpu_sampler.sample()
    assert gpu_err["gpu_metrics_available"] is False


# ---------------------------------------------------------------------------
# studio_scheduler.main
# ---------------------------------------------------------------------------


def test_scheduler_process_imports_branches(client, project_id, tmp_path, monkeypatch):
    from studio_api.db import session_scope
    from studio_api.models import ImportJob, UploadSession
    from studio_api.settings import settings
    from studio_scheduler import main as scheduler

    cfg = settings()

    # Non-sqlite database_url bypasses flock and delegates directly to _process_imports.
    monkeypatch.setattr(scheduler, "_process_imports", lambda config, limit: 7)
    pg_cfg = SimpleNamespace(database_url="postgresql://localhost/studio", data_root=tmp_path)
    assert scheduler.process_imports(pg_cfg, limit=3) == 7

    # SQLite flock contention returns 0.
    monkeypatch.setattr(fcntl, "flock", lambda *a, **kw: (_ for _ in ()).throw(BlockingIOError()))
    assert scheduler.process_imports(cfg) == 0
    monkeypatch.undo()

    # Real _process_imports:
    # 1) INSPECTING job is reset to QUEUED before processing;
    # 2) upload job logs OSError when unlinking partial_path fails;
    # 3) job whose state becomes COMPLETED before locking is skipped.
    partial = tmp_path / "partial.bin"
    partial.write_bytes(b"payload")

    with session_scope() as session:
        upload = UploadSession(
            project_id=project_id,
            filename="partial.bin",
            expected_bytes=7,
            offset=7,
            state="IMPORTING",
            partial_path=str(partial),
            created_by="test",
        )
        session.add(upload)
        session.flush()
        job1 = ImportJob(
            project_id=project_id,
            state="INSPECTING",
            source_kind="upload",
            source_path=str(partial),
            request={"upload_id": upload.id},
            created_by="test",
        )
        job2 = ImportJob(
            project_id=project_id,
            state="QUEUED",
            source_kind="register",
            source_path=str(partial),
            request={},
            created_by="test",
        )
        session.add_all([job1, job2])
        session.flush()
        j1_id, j2_id = job1.id, job2.id

    seen_states: list[tuple[str, str]] = []

    def fake_process_import(session, job, config, correlation_id):
        seen_states.append((job.id, job.state))
        job.state = "COMPLETED"
        # Transition job2 out of active states before the loop picks it up.
        other = session.get(ImportJob, j2_id)
        if other is not None and other.id != job.id:
            other.state = "COMPLETED"

    monkeypatch.setattr(scheduler.resources_service, "process_import_job", fake_process_import)
    orig_unlink = Path.unlink

    def failing_unlink(self, missing_ok=False):
        if self == partial:
            raise OSError("busy")
        return orig_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", failing_unlink)

    processed = scheduler.process_imports(cfg, limit=4)
    assert processed == 1
    assert seen_states == [(j1_id, "QUEUED")]


def test_scheduler_process_restores_lock_skip_and_failure_cleanup(client, project_id, tmp_path, monkeypatch):
    from studio_api.db import session_scope
    from studio_api.models import Archive, RestoreJob
    from studio_scheduler import main as scheduler

    # Contended restore lock returns 0.
    monkeypatch.setattr(fcntl, "flock", lambda *a, **kw: (_ for _ in ()).throw(BlockingIOError()))
    assert scheduler.process_restores() == 0
    monkeypatch.undo()

    with session_scope() as session:
        archive = Archive(
            project_id=project_id,
            path=str(tmp_path / "a.tar"),
            sha256="a" * 64,
            bytes=10,
            created_by="test",
        )
        session.add(archive)
        session.flush()
        r1 = RestoreJob(
            archive_id=archive.id, project_id=project_id, state="QUEUED", request={}, result={}, created_by="test"
        )
        r2 = RestoreJob(
            archive_id=archive.id, project_id=project_id, state="QUEUED", request={}, result={}, created_by="test"
        )
        session.add_all([r1, r2])
        session.flush()
        r1_id, r2_id = r1.id, r2.id

    def failing_restore(session, job, cfg):
        # Transition r2 out of QUEUED so next iteration exercises the skip branch.
        other = session.get(RestoreJob, r2_id)
        if other is not None:
            other.state = "COMPLETED"
            session.commit()
        raise RuntimeError("corrupt tar")

    monkeypatch.setattr(scheduler.admin_service, "process_restore_job", failing_restore)
    with monkeypatch.context() as mp:
        mp.setattr(scheduler.shutil, "rmtree", lambda *a, **kw: (_ for _ in ()).throw(OSError("cannot remove")))
        assert scheduler.process_restores(limit=4) == 1
    with session_scope() as session:
        failed = session.get(RestoreJob, r1_id)
        assert failed is not None
        assert failed.state == "FAILED"
        assert "RuntimeError" in failed.result["error"]

    # Second failing restore where target directory does not exist exercises FileNotFoundError pass.
    with session_scope() as session:
        r3 = RestoreJob(
            archive_id=archive.id, project_id=project_id, state="QUEUED", request={}, result={}, created_by="test"
        )
        session.add(r3)
        session.flush()
        r3_id = r3.id
    monkeypatch.setattr(
        scheduler.admin_service, "process_restore_job", lambda s, j, c: (_ for _ in ()).throw(RuntimeError("missing"))
    )
    assert scheduler.process_restores(limit=4) == 1
    with session_scope() as session:
        failed3 = session.get(RestoreJob, r3_id)
        assert failed3 is not None and failed3.state == "FAILED"


def test_scheduler_expire_reservations_mark_workers_offline_tick_and_main(client, monkeypatch):
    from studio_api.db import session_scope
    from studio_api.models import Worker
    from studio_api.settings import settings
    from studio_scheduler import main as scheduler

    cfg = settings()
    # Empty reservations table returns 0 immediately.
    assert scheduler.expire_reservations() == 0

    now = datetime.now(timezone.utc)
    with session_scope() as session:
        session.add_all(
            [
                Worker(name="stale-none", token_hash="1" * 64, status="ONLINE", last_heartbeat=None),
                Worker(
                    name="stale-old",
                    token_hash="2" * 64,
                    status="ONLINE",
                    last_heartbeat=now - timedelta(hours=1),
                ),
                Worker(name="fresh", token_hash="3" * 64, status="ONLINE", last_heartbeat=now),
            ]
        )

    assert scheduler.mark_workers_offline(cfg) == 2
    with session_scope() as session:
        statuses = {w.name: w.status for w in session.scalars(select(Worker)).all()}
    assert statuses == {"stale-none": "OFFLINE", "stale-old": "OFFLINE", "fresh": "ONLINE"}

    # tick() runs all tasks and calls native_engine.reconcile when engine_sha256 is set.
    reconciled_engine = {"called": False}
    monkeypatch.setattr(
        scheduler.native_engine,
        "reconcile",
        lambda session: reconciled_engine.__setitem__("called", True),
    )
    monkeypatch.setattr(cfg, "engine_sha256", "a" * 64)
    summary = scheduler.tick(cfg)
    assert set(summary) == {"imports", "restores", "reconciled", "reservations_released", "workers_offline"}
    assert reconciled_engine["called"] is True

    # _stop raises SystemExit(0).
    with pytest.raises(SystemExit) as exc:
        scheduler._stop(signal.SIGTERM, None)
    assert exc.value.code == 0

    # run() -> main() executes setup + one loop tick and stops cleanly on SystemExit.
    ticks: list[dict] = []
    monkeypatch.setattr(scheduler.logging, "basicConfig", lambda **kwargs: None)
    monkeypatch.setattr(scheduler.signal, "signal", lambda sig, fn: None)
    monkeypatch.setattr(scheduler, "tick", lambda c: ticks.append({"ok": True}) or {"ok": True})
    monkeypatch.setattr(scheduler.time, "sleep", lambda _s: (_ for _ in ()).throw(SystemExit(0)))
    with pytest.raises(SystemExit) as main_exc:
        scheduler.run()
    assert main_exc.value.code == 0
    assert len(ticks) == 1


# ---------------------------------------------------------------------------
# studio_preview.main
# ---------------------------------------------------------------------------


def test_preview_cache_overwrite_eviction_and_inside_oserror(tmp_path, monkeypatch):
    from studio_preview import main as preview

    cache = preview._Cache()
    monkeypatch.setattr(preview, "CACHE_ENTRIES", 2)
    monkeypatch.setattr(preview, "CACHE_BYTES", 10)

    cache.put("k1", b"1234")
    cache.put("k1", b"12345")  # overwrite same key
    assert cache.get("k1") == b"12345"
    assert cache._bytes == 5

    cache.put("k2", b"abcde")
    assert cache._bytes == 10
    cache.put("k3", b"xy")  # exceeds both entry count and byte budget -> evicts k1
    assert cache.get("k1") is None
    assert cache.get("k3") == b"xy"

    # Path.resolve() raising OSError -> _inside returns False.
    class UnresolvablePath:
        def resolve(self):
            raise OSError("cannot resolve")

    assert preview._inside(UnresolvablePath()) is False  # type: ignore[arg-type]


def test_preview_tile_and_science_error_branches_and_run(tmp_path, monkeypatch):
    from studio_preview import main as preview

    # Create a 2D store and a 3D store under tmp_path.
    store2d = tmp_path / "z2d"
    (store2d / "0").mkdir(parents=True)
    (store2d / "0" / ".zarray").write_text(
        json.dumps(
            {
                "zarr_format": 2,
                "shape": [4, 4],
                "chunks": [2, 2],
                "dtype": "<u2",
                "compressor": None,
                "filters": None,
                "fill_value": 0,
                "order": "C",
                "dimension_separator": ".",
            }
        )
    )
    store3d = tmp_path / "z3d"
    (store3d / "0").mkdir(parents=True)
    (store3d / "0" / ".zarray").write_text(
        json.dumps(
            {
                "zarr_format": 2,
                "shape": [4, 8, 8],
                "chunks": [2, 2, 2],
                "dtype": "<u2",
                "compressor": None,
                "filters": None,
                "fill_value": 0,
                "order": "C",
                "dimension_separator": ".",
            }
        )
    )
    (store3d / "0" / "0.0.0").write_bytes(np.zeros((2, 2, 2), dtype="<u2").tobytes())

    monkeypatch.setattr(preview, "managed_roots", lambda: [tmp_path])
    preview.CACHE._items.clear()
    preview.CACHE._bytes = 0
    client = TestClient(preview.app)
    hdrs = {"X-Preview-Token": "test-preview-token"}

    # Invalid array level -> 422
    r = client.post(
        "/tile",
        headers=hdrs,
        json={"path": str(store3d), "level": "..", "plane": "xy", "index": 0, "window": [0, 2, 0, 2]},
    )
    assert r.status_code == 422

    # Busy tile semaphore -> 429
    acquired = 0
    try:
        while preview.SEMAPHORE.acquire(blocking=False):
            acquired += 1
        r = client.post(
            "/tile",
            headers=hdrs,
            json={"path": str(store3d), "level": "0", "plane": "xy", "index": 0, "window": [0, 2, 0, 2]},
        )
        assert r.status_code == 429
        assert r.headers["Retry-After"] == "1"
    finally:
        for _ in range(acquired):
            preview.SEMAPHORE.release()

    # 2D array -> 422
    r = client.post(
        "/tile",
        headers=hdrs,
        json={"path": str(store2d), "level": "0", "plane": "xy", "index": 0, "window": [0, 2, 0, 2]},
    )
    assert r.status_code == 422
    assert "3D ZYX" in r.json()["detail"]

    # Chunk budget exceeded -> 413
    with monkeypatch.context() as mp:
        mp.setattr(preview, "MAX_CHUNKS", 1)
        r = client.post(
            "/tile",
            headers=hdrs,
            json={"path": str(store3d), "level": "0", "plane": "xy", "index": 0, "window": [0, 4, 0, 4]},
        )
        assert r.status_code == 413
        assert "chunk budget" in r.json()["detail"]

    # ValueError inside tile rendering -> 422
    with monkeypatch.context() as mp:
        mp.setattr(preview.zarr2, "read_region", lambda *a, **kw: (_ for _ in ()).throw(ValueError("bad dtype")))
        r = client.post(
            "/tile",
            headers=hdrs,
            json={"path": str(store3d), "level": "0", "plane": "xy", "index": 0, "window": [0, 2, 0, 2]},
        )
        assert r.status_code == 422
        assert r.json()["detail"] == "bad dtype"

    # /science/{name} auth, unknown name, busy semaphore, TypeError, KeyError
    assert (
        client.post("/science/field.range", headers={"X-Preview-Token": "wrong"}, json={"args": {}}).status_code == 401
    )
    assert client.post("/science/unknown.fn", headers=hdrs, json={"args": {}}).status_code == 404

    with monkeypatch.context() as mp:
        mp.setattr(preview, "SCIENCE_WAIT_SECONDS", 0.005)
        sci_acquired = 0
        try:
            while preview.SCIENCE.acquire(blocking=False):
                sci_acquired += 1
            r = client.post("/science/field.range", headers=hdrs, json={"args": {"kind": "npy", "path": "/x"}})
            assert r.status_code == 429
        finally:
            for _ in range(sci_acquired):
                preview.SCIENCE.release()

    # TypeError (unexpected kwarg) -> 422 kind="type"
    r_type = client.post("/science/field.range", headers=hdrs, json={"args": {"bogus": 1}})
    assert r_type.status_code == 422
    assert r_type.json()["kind"] == "type"

    # KeyError from science function -> 422 kind="key"
    with monkeypatch.context() as mp:
        mp.setattr(preview, "resolve", lambda name: (lambda **kw: (_ for _ in ()).throw(KeyError("missing")), False))
        r_key = client.post("/science/field.range", headers=hdrs, json={"args": {}})
        assert r_key.status_code == 422
        assert r_key.json()["kind"] == "key"

    # run() passes settings to uvicorn.run
    import uvicorn

    called: dict = {}
    monkeypatch.setattr(uvicorn, "run", lambda app_ref, **kwargs: called.update(app=app_ref, **kwargs))
    preview.run()
    assert called["app"] == "studio_preview.main:app"
    assert called["port"] == preview.preview_settings().preview_port
