"""Run the real host orchestration launcher against bounded test processes.

The science service is started through ``docker run`` of the Studio image; a fake
docker client records the call and serves the fake service.
"""

import os
import shlex
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


@pytest.fixture
def stack(tmp_path):
    root = tmp_path / "studio with spaces"
    (root / "tools").mkdir(parents=True)
    shutil.copy2(ROOT / "tools/local_stack.sh", root / "tools/local_stack.sh")
    binaries = root / ".venv/bin"
    binaries.mkdir(parents=True)
    python = binaries / "python"
    python.write_text(
        f'#!/bin/bash\nif [[ "$1 $2" == "-m alembic" ]]; then exit 0; fi\nexec {shlex.quote(sys.executable)} "$@"\n'
    )
    python.chmod(0o755)
    api_port, preview_port = port(), port()
    for role in ("api", "preview", "worker", "scheduler"):
        service = binaries / f"studio-{role}"
        service.write_text(
            f"#!{sys.executable}\n"
            + (
                "import http.server\nclass Handler(http.server.BaseHTTPRequestHandler):\n def do_GET(self):\n  self.send_response(200);self.end_headers()\n"
                f'http.server.HTTPServer(("127.0.0.1", {api_port if role == "api" else preview_port}), Handler).serve_forever()\n'
                if role in ("api", "preview")
                else 'import subprocess,sys,time\nsubprocess.Popen([sys.executable,"-c","import time;time.sleep(120)"])\ntime.sleep(120)\n'
            )
        )
        service.chmod(0o755)
    data = tmp_path / "managed data"
    config = {
        "STUDIO_DATA_ROOT": str(data),
        "STUDIO_DATABASE_URL": "sqlite:////custom/database.db",
        "STUDIO_API_PORT": str(api_port),
        "STUDIO_PREVIEW_PORT": str(preview_port),
        "STUDIO_WEB_ROOT": str(root / "apps/web/dist"),
        "WINDING_FIELD_CLI_IMAGE": "wf-cli@sha256:" + "a" * 64,
        "STUDIO_SCIENCE_IMAGE": "winding-field-studio-backend:test",
    }
    (root / ".studio-runtime.sh").write_text(
        "".join(f"export {key}={shlex.quote(value)}\n" for key, value in config.items())
    )
    docker = binaries / "docker"
    calls = tmp_path / "docker-calls"
    docker.write_text(
        f'#!/bin/bash\nprintf "%s\\n" "$*" >> {shlex.quote(str(calls))}\n'
        'if [[ "$1" == run ]]; then exec "${@: -1}"; fi\nexit 0\n'
    )
    docker.chmod(0o755)

    def invoke(action):
        return subprocess.run(
            ["bash", str(root / "tools/local_stack.sh"), action],
            env=dict(os.environ),
            capture_output=True,
            text=True,
            timeout=20,
        )

    yield root, data, invoke
    invoke("stop")


def test_generated_config_selects_data_root_and_status_never_calls_docker(stack):
    root, data, invoke = stack
    result = invoke("status")
    assert result.returncode == 0, result.stderr
    assert (data / "dev").is_dir()
    assert not (root.parent / "docker-calls").exists()


def test_science_service_runs_in_the_studio_image_with_read_only_data(stack):
    root, data, invoke = stack
    try:
        result = invoke("start")
        assert result.returncode == 0, result.stdout + result.stderr
        for _ in range(50):  # ownership is established once each service has called setsid
            if invoke("status").stdout.count(" running ") == 4:
                break
            time.sleep(0.1)
        calls = (root.parent / "docker-calls").read_text().splitlines()
        run = next(line for line in calls if line.startswith("run "))
        assert "winding-field-studio-backend:test studio-preview" in run
        assert "STUDIO_CLI_IMAGE=wf-cli@sha256:" + "a" * 64 in run
        assert f"{data}:{data}:ro" in run and "--network host" in run
    finally:
        stopped = invoke("stop")
    assert stopped.returncode == 0, stopped.stdout + stopped.stderr
    assert any(
        line.startswith("rm -f studio-science-") for line in (root.parent / "docker-calls").read_text().splitlines()
    )


def test_start_refuses_without_the_pinned_images(stack):
    root, data, invoke = stack
    with (root / ".studio-runtime.sh").open("a") as stream:
        stream.write("export WINDING_FIELD_CLI_IMAGE=''\nexport STUDIO_SCIENCE_IMAGE=''\n")
    result = invoke("start")
    assert result.returncode != 0
    assert "CLI image" in result.stderr and "STUDIO_SCIENCE_IMAGE" in result.stderr
    assert not list((data / "dev").glob("*.pid"))


def test_relative_data_root_is_resolved_from_checkout_not_caller(stack):
    root, _, invoke = stack
    with (root / ".studio-runtime.sh").open("a") as stream:
        stream.write("export STUDIO_DATA_ROOT=./relative-data\n")
    assert invoke("status").returncode == 0
    assert (root / "relative-data/dev").is_dir()
    assert not (root.parent.parent / "relative-data").exists()


def test_native_start_status_logs_and_stop_owned_groups(stack):
    _, data, invoke = stack
    sentinel = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(120)"])
    try:
        result = invoke("start")
        assert result.returncode == 0, result.stdout + result.stderr
        assert "http://127.0.0.1:" in result.stdout and "/v1" not in result.stdout
        assert invoke("status").stdout.count(" running ") == 4
        assert invoke("start").stdout.count("already running") == 4
        assert invoke("logs").returncode == 0
        groups = {path.read_text().strip() for path in (data / "dev").glob("*.pid")}
        assert invoke("stop").returncode == 0
        assert invoke("status").stdout.count(" stopped") == 4
        assert not list((data / "dev").glob("*.pid"))
        rows = subprocess.check_output(["ps", "-eo", "pgid=,stat="], text=True).splitlines()
        assert not any(row.split()[0] in groups and "Z" not in row.split()[1] for row in rows if row.split())
        assert sentinel.poll() is None
    finally:
        sentinel.terminate()
        sentinel.wait()


def test_stop_refuses_unowned_pid(stack):
    _, data, invoke = stack
    invoke("status")
    directory = data / "dev"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "worker.pid").write_text(str(os.getpid()))
    result = invoke("stop")
    assert result.returncode != 0
    assert "ownership" in result.stderr
    (directory / "worker.pid").unlink()


def test_failed_start_cleans_only_newly_started_services(stack):
    root, data, invoke = stack
    api = root / ".venv/bin/studio-api"
    api.write_text("#!/bin/bash\nexit 42\n")
    result = invoke("start")
    assert result.returncode != 0
    assert invoke("status").stdout.count(" stopped") == 4
    assert not list((data / "dev").glob("*.pid"))
