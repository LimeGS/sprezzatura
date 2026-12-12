"""Every CLI call runs in the pinned image; there is no host execution path."""

import os
import signal
from pathlib import Path

import pytest
import studio_worker.launcher as launcher
from studio_worker.launcher import RuntimeImageRequired, container_mounts, containerize, validate_cli_argv

WORK = Path("/srv/studio/workspaces/run-1")
OUT = WORK / "cli-output"
IMAGE = "wf-cli@sha256:" + "a" * 64
ENV = {
    "STUDIO_WORKER_CONTAINER_IMAGE": IMAGE,
    "STUDIO_WORKER_CONTAINER_MOUNTS": "",
    "STUDIO_OPERATION_ID": "wf.field",
    "STUDIO_ATTEMPT_ID": "attempt-1",
    "STUDIO_WORKER_NAME": "worker-a",
}


@pytest.mark.parametrize(
    "argv",
    [
        ["/opt/python", "-m", "winding_field", "export-sheets", "--output", str(OUT)],
        ["/usr/bin/python3", "-m", "winding_field", "prepared", "mesh", "--output", str(OUT)],
        ["/host/venv/bin/winding-field", "run", "--output", str(OUT)],
        ["winding-field", "resume", str(OUT), "--field-sweeps", "8"],
    ],
)
def test_every_cli_operation_is_containerized(argv):
    out = containerize(argv, ENV, WORK, output_path=str(OUT))
    assert out[:4] == ["docker", "run", "--rm", "--init"]
    assert out[out.index("--name") + 1] == "studio-attempt-attempt-1"
    assert "WINDING_SLIM_BACKEND=cuda" in out
    assert "studio.worker=worker-a" in out and "studio.operation=wf.field" in out
    assert out[out.index(IMAGE) + 1 :] == launcher.cli_tail(argv)
    assert not any("/host/venv" in item or item == "/opt/python" for item in out)


def test_missing_image_refuses_instead_of_running_on_the_host():
    argv = ["/opt/python", "-m", "winding_field", "status"]
    with pytest.raises(RuntimeImageRequired):
        containerize(argv, {"STUDIO_ATTEMPT_ID": "a"}, WORK)


def test_production_requires_a_digest_pinned_image():
    argv = ["winding-field", "status"]
    with pytest.raises(RuntimeImageRequired):
        containerize(argv, {**ENV, "STUDIO_ENV": "production", "STUDIO_WORKER_CONTAINER_IMAGE": "wf-cli:latest"}, WORK)
    assert IMAGE in containerize(argv, {**ENV, "STUDIO_ENV": "production"}, WORK)


@pytest.mark.parametrize(
    "argv",
    [
        ["/bin/sh", "-c", "id"],
        ["/opt/python", "-m", "os"],
        ["/opt/python", "-c", "import winding_field"],
        ["/opt/python", "-m", "winding_field_evil", "run"],
    ],
)
def test_non_cli_argv_is_refused(argv):
    with pytest.raises(ValueError):
        validate_cli_argv(argv)


def test_mounts_are_derived_from_the_attempt(tmp_path):
    data = tmp_path / "data"
    workspace = data / "workspaces" / "run-1"
    output = workspace / "cli-output"
    config = data / "flattening-configs" / "abc.json"
    ct = tmp_path / "ct"
    for folder in (output, config.parent, ct):
        folder.mkdir(parents=True)
    config.write_text("{}")
    env = {
        **ENV,
        "STUDIO_DATA_ROOT": str(data),
        "WINDING_CT_ROOTS": str(ct),
        "STUDIO_WORKER_CONTAINER_MOUNTS": f"{tmp_path / 'bulk'}:rw",
    }
    tail = ["export-sheets", "--flattening-config", str(config), f"--mesh={output}", "--level", "3"]
    mounts = dict(container_mounts(tail, env, workspace, str(output)))
    assert mounts[str(workspace)] == "rw"
    assert str(output) not in mounts  # covered by the writable workspace
    assert mounts[str(data)] == "ro"
    assert str(config.parent) not in mounts  # covered by the read-only data root
    assert mounts[str(ct)] == "ro"
    assert mounts[str(tmp_path / "bulk")] == "rw"


def test_argument_inputs_outside_known_roots_are_read_only(tmp_path):
    external = tmp_path / "external" / "field.npy"
    external.parent.mkdir()
    external.write_bytes(b"x")
    mounts = dict(container_mounts(["prepared", "mesh", "--config", str(external)], ENV, tmp_path / "work"))
    assert mounts[str(external.parent)] == "ro"


def test_root_mount_is_refused(tmp_path):
    with pytest.raises(ValueError):
        container_mounts(["status"], {**ENV, "STUDIO_WORKER_CONTAINER_MOUNTS": "/:rw"}, tmp_path)


def test_gpus_and_forwarded_environment():
    env = {**ENV, "STUDIO_WORKER_CONTAINER_GPUS": "all", "CUDA_VISIBLE_DEVICES": "1", "WINDING_CT_ROOTS": "/ct"}
    out = containerize(["winding-field", "field"], env, WORK)
    assert out[out.index("--gpus") + 1] == "all"
    forwarded = [out[i + 1] for i, item in enumerate(out) if item == "-e"]
    assert {"CUDA_VISIBLE_DEVICES", "WINDING_CT_ROOTS", "STUDIO_ATTEMPT_ID"} <= set(forwarded)
    assert "--gpus" not in containerize(["winding-field", "status"], ENV, WORK)


class FakeProcess:
    pid = os.getpid()
    stdout = stderr = None

    def poll(self):
        return None

    def wait(self, timeout=None):
        return 0


def _capture(monkeypatch):
    captured = {"docker": []}

    def fake_popen(argv, **kwargs):
        captured["argv"] = argv
        captured["env"] = kwargs["env"]
        return FakeProcess()

    def fake_run(argv, **kwargs):
        captured["docker"].append(argv[1:])

        class Result:
            returncode = 0
            stdout = ""

        return Result()

    monkeypatch.setattr(launcher.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(launcher.subprocess, "run", fake_run)
    monkeypatch.setattr(launcher, "default_policy", lambda: launcher.LauncherPolicy(("/usr/bin/docker",)))
    monkeypatch.setattr(launcher.shutil, "which", lambda name: "/usr/bin/docker" if name == "docker" else None)
    monkeypatch.setattr(launcher.os, "killpg", lambda *a: captured.setdefault("killpg", []).append(a))
    return captured


def test_launch_uses_worker_environment_and_container_signals(tmp_path, monkeypatch):
    captured = _capture(monkeypatch)
    for key, value in ENV.items():
        monkeypatch.setenv(key, value)
    work = tmp_path / "work"
    argv = ["/opt/python", "-m", "winding_field", "export-sheets", "--output", str(work)]
    running = launcher.launch(
        argv=argv,
        env={"STUDIO_OPERATION_ID": "wf.export_sheets", "STUDIO_ATTEMPT_ID": "attempt-9"},
        cwd=work,
        logs=tmp_path / "logs",
    )
    assert captured["argv"][:3] == ["docker", "run", "--rm"]
    assert captured["argv"][captured["argv"].index(IMAGE) + 1] == "export-sheets"
    assert "STUDIO_WORKER_CONTAINER_IMAGE" not in captured["env"]
    assert running.identity()["container"] == "studio-attempt-attempt-9"
    running.signal_group(signal.SIGTERM)
    assert ["kill", "--signal", "SIGTERM", "studio-attempt-attempt-9"] in captured["docker"]
    assert "killpg" not in captured  # SIGTERM goes to the container, not the docker client
    running.signal_group(signal.SIGKILL)
    assert ["kill", "--signal", "SIGKILL", "studio-attempt-attempt-9"] in captured["docker"]
    assert captured["killpg"]


def test_launch_without_image_refuses(tmp_path, monkeypatch):
    _capture(monkeypatch)
    monkeypatch.delenv("STUDIO_WORKER_CONTAINER_IMAGE", raising=False)
    with pytest.raises(RuntimeImageRequired):
        launcher.launch(argv=["winding-field", "status"], env={}, cwd=tmp_path, logs=tmp_path / "logs")


def test_orphans_of_this_worker_are_killed(monkeypatch):
    calls = []

    def fake_docker(*args, timeout=15):
        calls.append(args)

        class Result:
            returncode = 0
            stdout = "c1\nc2\n" if args[0] == "ps" else ""

        return Result()

    monkeypatch.setattr(launcher, "_docker", fake_docker)
    monkeypatch.setattr(launcher, "docker_binary", lambda: "/usr/bin/docker")
    assert launcher.reap_orphans(ENV) == ["c1", "c2"]
    assert ("kill", "c1", "c2") in calls
    assert "label=studio.worker=worker-a" in calls[0]


def test_no_extra_mounts_unless_configured(tmp_path):
    env = {key: value for key, value in ENV.items() if key != "STUDIO_WORKER_CONTAINER_MOUNTS"}
    mounts = dict(container_mounts(["status"], env, tmp_path / "work"))
    assert mounts == {str(tmp_path / "work"): "rw"}


def test_memory_limits_apply_only_when_configured():
    argv = ["winding-field", "status", str(OUT)]
    assert "--memory" not in containerize(argv, ENV, WORK)
    limited = containerize(
        argv, {**ENV, "STUDIO_WORKER_CONTAINER_MEMORY": "21g", "STUDIO_WORKER_CONTAINER_MEMORY_SWAP": "64g"}, WORK
    )
    assert limited[limited.index("--memory") + 1] == "21g"
    assert limited[limited.index("--memory-swap") + 1] == "64g"
    assert limited.index("--memory") < limited.index(IMAGE)


def test_cuda_slim_worker_checks_actual_image_and_requires_gpu():
    requested = ["winding-field", "export-sheets", "--output", str(OUT)]
    env = {**ENV, "STUDIO_CUDA_SLIM_SHA256": "e" * 64}
    with pytest.raises(RuntimeImageRequired):
        containerize(requested, env, WORK)
    out = containerize(requested, {**env, "STUDIO_WORKER_CONTAINER_GPUS": "device=0"}, WORK)
    assert out[out.index("--entrypoint") + 1] == "/opt/winding-field/bin/python"
    assert out[out.index(IMAGE) + 1 :] == ["-I", "-c", launcher.CUDA_SLIM_EXEC, "e" * 64, *requested[1:]]


@pytest.mark.parametrize("recipe,identity", [("historical", "a" * 64), ("cuda-resident-fp64-v1", "b" * 64)])
def test_worker_exec_refuses_replaced_solver_before_running_cli(monkeypatch, recipe, identity):
    import sys
    from types import ModuleType

    package = ModuleType("winding_field.flattening")
    package.slim_cuda = ModuleType("slim_cuda")
    package.slim_cuda.RECIPE = "cuda-resident-fp64-v1"
    package.slim_cuda.identity = lambda: {"source_sha256": identity}
    dispatch = ModuleType("winding_field.flattening.flatboi")
    dispatch.native_slim_recipe = lambda: recipe
    monkeypatch.setitem(sys.modules, "winding_field.flattening", package)
    monkeypatch.setitem(sys.modules, "winding_field.flattening.flatboi", dispatch)
    monkeypatch.setattr(sys, "argv", ["-c", "a" * 64, "export-sheets"])
    monkeypatch.setenv("WINDING_SLIM_BACKEND", "cuda")
    monkeypatch.setattr(os, "execv", lambda *args: pytest.fail("a changed worker image must not start the CLI"))
    with pytest.raises(SystemExit, match="identity differs"):
        exec(launcher.CUDA_SLIM_EXEC, {})
