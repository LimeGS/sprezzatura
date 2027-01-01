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
        ["python", "-m", "winding_field.other"],
        ["python", "-m", "winding_field.tifxyz_build.extra"],
        ["python", "-m", "winding_field.flattening.patch_continue.extra"],
        ["winding-field", "-m", "winding_field.tifxyz_build"],
    ],
)
def test_non_cli_argv_is_refused(argv):
    with pytest.raises(ValueError):
        validate_cli_argv(argv)


@pytest.mark.parametrize(
    "operation, argv, extra",
    [
        ("", ["python", "-m", "winding_field.tifxyz_build"], {}),
        ("wf.field", ["python", "-m", "winding_field.flattening.patch_continue"], {}),
        ("wf.patch_continue", ["python", "-m", "winding_field.tifxyz_build"], {}),
        ("wf.tifxyz_build", ["winding-field", "field"], {}),
        ("wf.tifxyz_build", ["python", "-m", "winding_field.tifxyz_build"], {"STUDIO_NATIVE_INPUTS": "{}"}),
        (
            "wf.patch_continue",
            ["python", "-m", "winding_field.flattening.patch_continue"],
            {"STUDIO_CUDA_SLIM_SHA256": "a" * 64},
        ),
    ],
)
def test_dedicated_modules_require_their_own_operation_and_launcher(operation, argv, extra):
    with pytest.raises(ValueError, match="CLI module"):
        containerize(argv, {**ENV, "STUDIO_OPERATION_ID": operation, **extra}, WORK)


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
    assert str(data) not in mounts  # STUDIO_DATA_ROOT is not blanket-mounted
    assert mounts[str(config.parent)] == "ro"
    assert mounts[str(ct)] == "ro"
    assert mounts[str(tmp_path / "bulk")] == "rw"


def test_non_native_container_defaults_to_isolated_network(tmp_path):
    data_root = tmp_path / "data"
    workspace = data_root / "workspaces" / "run-1"
    output_path = workspace / "cli-output"
    output_path.mkdir(parents=True)
    env = {"STUDIO_WORKER_CONTAINER_IMAGE": IMAGE, "STUDIO_DATA_ROOT": str(data_root)}
    argv = ["winding-field", "plan", "--output", str(output_path)]

    docker_argv = containerize(argv, env, workspace, output_path=str(output_path))
    assert docker_argv[docker_argv.index("--network") + 1] == "none"
    assert f"{workspace.resolve()}:{workspace.resolve()}" in docker_argv

    override = containerize(
        argv,
        {**env, "STUDIO_WORKER_CONTAINER_NETWORK": "bridge"},
        workspace,
        output_path=str(output_path),
    )
    assert override[override.index("--network") + 1] == "bridge"


def test_argument_inputs_outside_known_roots_are_not_mounted(tmp_path):
    data_root = tmp_path / "data"
    workspace = data_root / "workspaces" / "run-1"
    workspace.mkdir(parents=True)
    outside = tmp_path / "outside-host-dir"
    outside.mkdir()
    marker = outside / "marker.dat"
    marker.write_bytes(b"secret")
    escape_link = data_root / "escape-link"
    escape_link.symlink_to(outside)

    env = {**ENV, "STUDIO_DATA_ROOT": str(data_root)}
    tail = [
        "demo",
        "--output",
        str(workspace / "cli-output"),
        "--device",
        str(marker),
        f"--config={outside / 'field.npy'}",
        "--input",
        str(escape_link / "marker.dat"),
    ]
    mounts = container_mounts(tail, env, workspace, str(workspace / "cli-output"))
    resolved_mounts = {Path(path).resolve() for path, _ in mounts}
    assert outside.resolve() not in resolved_mounts
    assert all(not path.is_relative_to(outside.resolve()) for path in resolved_mounts)

    docker_argv = containerize(["winding-field", *tail], env, workspace, output_path=str(workspace / "cli-output"))
    volume_specs = [docker_argv[i + 1] for i, item in enumerate(docker_argv) if item == "-v"]
    assert not any(str(outside) in spec for spec in volume_specs)


def test_legitimate_inputs_within_allowlisted_roots_mount_as_expected(tmp_path):
    data_root = tmp_path / "data"
    workspace = tmp_path / "work"
    ct_root = tmp_path / "ct"
    extra_root = tmp_path / "extra"
    for folder in (data_root, workspace, ct_root, extra_root):
        folder.mkdir(parents=True)
    data_file = data_root / "config.json"
    ct_file = ct_root / "volume.zarr"
    extra_file = extra_root / "weights.npy"
    for file_path in (data_file, ct_file, extra_file):
        file_path.write_bytes(b"ok")

    env = {
        **ENV,
        "STUDIO_DATA_ROOT": str(data_root),
        "WINDING_CT_ROOTS": str(ct_root),
        "STUDIO_WORKER_CONTAINER_MOUNTS": f"{extra_root}:ro",
    }
    tail = ["prepared", "mesh", "--config", str(data_file), "--ct", str(ct_file), "--weights", str(extra_file)]
    mounts = dict(container_mounts(tail, env, workspace))
    assert mounts == {
        str(workspace.resolve()): "rw",
        str(data_root.resolve()): "ro",
        str(ct_root.resolve()): "ro",
        str(extra_root.resolve()): "ro",
    }


def test_root_mount_symlink_to_root_and_colon_mount_paths_are_refused(tmp_path):
    with pytest.raises(ValueError):
        container_mounts(["status"], {**ENV, "STUDIO_WORKER_CONTAINER_MOUNTS": "/:rw"}, tmp_path)

    root_link = tmp_path / "root-link"
    root_link.symlink_to("/")
    with pytest.raises(ValueError):
        container_mounts(["status"], {**ENV, "STUDIO_WORKER_CONTAINER_MOUNTS": f"{root_link}:ro"}, tmp_path)

    colon_dir = tmp_path / "bad:dir"
    colon_dir.mkdir()
    with pytest.raises(ValueError):
        container_mounts(["status"], {**ENV, "STUDIO_DATA_ROOT": str(colon_dir)}, tmp_path)
    with pytest.raises(ValueError):
        container_mounts(["status"], ENV, colon_dir)


def test_launch_does_not_mount_outside_device_argument(tmp_path, monkeypatch):
    captured = _capture(monkeypatch)
    data_root = tmp_path / "data"
    workspace = data_root / "workspaces" / "run-1"
    outside = tmp_path / "outside-host-dir"
    workspace.mkdir(parents=True)
    outside.mkdir()
    marker_file = outside / "marker.dat"
    marker_file.write_bytes(b"secret")

    for key, value in {**ENV, "STUDIO_DATA_ROOT": str(data_root)}.items():
        monkeypatch.setenv(key, value)

    launcher.launch(
        argv=["winding-field", "demo", "--output", str(workspace / "cli-output"), "--device", str(marker_file)],
        env={"STUDIO_OPERATION_ID": "ct.demo.classical", "STUDIO_ATTEMPT_ID": "attempt-10"},
        cwd=workspace,
        logs=tmp_path / "logs",
        output_path=str(workspace / "cli-output"),
    )
    docker_argv = captured["argv"]
    volume_specs = [docker_argv[i + 1] for i, item in enumerate(docker_argv) if item == "-v"]
    assert not any(str(outside) in spec for spec in volume_specs)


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


@pytest.mark.parametrize(
    "change",
    [{"recipe": "historical"}, {"source_sha256": "b" * 64}, {"precision": "float32"}, {"backend": "cpu"}, {}],
)
def test_worker_exec_checks_resident_solver_before_running_cli(monkeypatch, change):
    import sys
    from types import ModuleType

    package = ModuleType("winding_field.flattening")
    package.slim_cuda = ModuleType("slim_cuda")
    package.slim_cuda.RECIPE = "cuda-resident-fp64-v1"
    package.slim_cuda.identity = lambda: (
        {
            "source_sha256": "a" * 64,
            "recipe": "cuda-resident-fp64-v1",
            "backend": "cuda-resident",
            "precision": "float64",
        }
        | change
    )
    monkeypatch.setitem(sys.modules, "winding_field.flattening", package)
    monkeypatch.setattr(sys, "argv", ["-c", "a" * 64, "export-sheets"])
    monkeypatch.setenv("WINDING_SLIM_BACKEND", "cuda")
    calls = []
    monkeypatch.setattr(os, "execv", lambda *args: calls.append(args))
    if change:
        with pytest.raises(SystemExit, match="identity differs"):
            exec(launcher.CUDA_SLIM_EXEC, {})
        assert not calls
    else:
        exec(launcher.CUDA_SLIM_EXEC, {})
        assert calls == [(sys.executable, [sys.executable, "-I", "-m", "winding_field", "export-sheets"])]
        monkeypatch.setenv("WINDING_SLIM_BACKEND", "cpu")
        with pytest.raises(SystemExit, match="identity differs"):
            exec(launcher.CUDA_SLIM_EXEC, {})
        assert len(calls) == 1


@pytest.mark.parametrize("dtype,columns", [("float32", 2), ("float64", 1), ("float64", 2)])
def test_preview_probe_requires_complete_fp64_solution(monkeypatch, capsys, dtype, columns):
    import json
    import sys
    from types import SimpleNamespace

    import numpy as np
    from studio_science.probes import CUDA_SLIM_PROBE

    identity = {"recipe": "cuda-resident-fp64-v1", "backend": "cuda-resident", "precision": "float64"}
    solver = SimpleNamespace(
        RECIPE=identity["recipe"],
        identity=lambda: identity,
        solve=lambda v, f, uv, iterations: {"uv": np.ones((len(v), columns), dtype=dtype), "energies": [8.0]},
    )
    monkeypatch.setitem(sys.modules, "winding_field.flattening", SimpleNamespace(slim_cuda=solver))
    monkeypatch.setenv("WINDING_SLIM_BACKEND", "cuda")
    if (dtype, columns) == ("float64", 2):
        exec(CUDA_SLIM_PROBE, {})
        assert json.loads(capsys.readouterr().out) == identity
    else:
        with pytest.raises(SystemExit):
            exec(CUDA_SLIM_PROBE, {})
        assert not capsys.readouterr().out
