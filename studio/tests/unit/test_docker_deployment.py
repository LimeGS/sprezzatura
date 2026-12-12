"""The Studio layer consumes, never reinstalls, the CLI image; science runs only in containers."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _cli_release():
    lines = (ROOT / "deploy/cli-image.env").read_text().splitlines()
    return {k: v.strip("'") for k, v in (line.split("=", 1) for line in lines if line and not line.startswith("#"))}


def test_cli_release_builds_from_an_immutable_commit():
    release = _cli_release()
    # ghcr.io tags: <version> is the CUDA build, <version>-cpu the CPU one.
    assert release["CLI_TAG"] == release["CLI_VERSION"]
    assert release["CLI_REPOSITORY"] == "ghcr.io/limegs/winding-field-cli"
    # A local fallback build uses the CLI's CUDA build arguments.
    assert release["CLI_BUILD_TORCH_VARIANT"] == "cu128"
    assert release["CLI_BUILD_BASE_IMAGE"].startswith("nvidia/cuda:")
    assert release["CLI_BUILD_NVIDIA_REQUIRE_CUDA"] == "cuda>=12.8"
    assert re.fullmatch(r"[0-9a-f]{40}", release["CLI_SOURCE_COMMIT"])
    assert release["CLI_SOURCE_REPO"] == "https://github.com/LimeGS/winding-field-cli.git"


def test_backend_inherits_pinned_cli_and_isolates_studio():
    dockerfile = (ROOT / "deploy/Dockerfile").read_text()
    assert "ARG CLI_IMAGE\n" in dockerfile
    assert "native_slim_recipe() == slim_cuda.RECIPE" in dockerfile
    assert "FROM ${CLI_IMAGE}" in dockerfile
    assert "uv venv --python /opt/winding-field/bin/python /opt/studio" in dockerfile
    assert "uv pip install --python /opt/studio/bin/python" in dockerfile
    assert "/app/build" not in dockerfile and ".egg-info" not in dockerfile
    assert "COPY packages " not in dockerfile and "COPY services " not in dockerfile
    assert dockerfile.count("--require-hashes --only-binary :all:") == 3
    control, rest = dockerfile.split("FROM base AS worker")
    worker, preview = rest.split("FROM ${CLI_IMAGE} AS preview")
    assert "FROM python:3.12." in control and "FROM ${CLI_IMAGE}" not in control
    assert "DOCKER_CLI_SHA256" in worker and "DOCKER_CLI_SHA256" not in control + preview
    assert "install worker" in worker and "install control" in control and "install preview" in preview
    assert "studio_worker.main" in worker and "studio_api.main, studio_scheduler.main" in control
    assert "WINDING_FIELD_CLI_SPEC" not in dockerfile
    assert "ENTRYPOINT []" in dockerfile
    assert "USER 10001:10001" in dockerfile
    assert "STUDIO_CONTRACT_PATH=/app/cli-contract.snapshot.json" in dockerfile
    assert "COPY deploy/candidate/ ./" in dockerfile
    assert "COPY cli-contract.snapshot.json" not in dockerfile
    assert "/opt/runtime-provenance/science.json" in dockerfile
    assert "STUDIO_WORKER_ALLOWED_EXECUTABLES" not in dockerfile
    assert re.search(r"ARG DOCKER_CLI_SHA256=[0-9a-f]{64}", dockerfile)


def test_compose_runs_cli_jobs_and_science_only_in_containers():
    compose = (ROOT / "docker-compose.yml").read_text()
    config = yaml.safe_load(compose)
    services = config["services"]
    assert "WINDING_FIELD_CLI_SPEC" not in compose
    assert "WINDING_FIELD_CLI_BIN" not in compose and "WINDING_FIELD_CLI_PYTHON" not in compose
    assert "STUDIO_WORKER_ALLOWED_EXECUTABLES" not in compose
    worker = services["worker"]
    required_image = worker["environment"]["STUDIO_WORKER_CONTAINER_IMAGE"]
    assert required_image.startswith("${WINDING_FIELD_CLI_IMAGE:?")
    assert services["preview"]["environment"]["STUDIO_CLI_IMAGE"] == required_image
    assert config["x-studio"]["build"]["args"]["CLI_IMAGE"] == required_image
    assert "/var/run/docker.sock:/var/run/docker.sock" in worker["volumes"]
    for name in ("preview", "worker"):
        assert "STUDIO_DATABASE_URL" not in services[name]["environment"]
        assert "STUDIO_OIDC_JWKS_URL" not in services[name]["environment"]
    assert "STUDIO_WORKER_TOKEN" not in services["preview"]["environment"]
    assert "STUDIO_PREVIEW_TOKEN" not in worker["environment"]
    # Studio always uses CUDA: CLI jobs get the GPUs and the science service reserves them.
    assert worker["environment"]["STUDIO_WORKER_CONTAINER_GPUS"] == "${STUDIO_WORKER_CONTAINER_GPUS:-all}"
    devices = services["preview"]["deploy"]["resources"]["reservations"]["devices"]
    assert devices == [{"driver": "nvidia", "count": "all", "capabilities": ["gpu", "compute", "utility"]}]
    assert not (ROOT / "docker-compose.gpu.yml").exists()
    for name in ("api", "scheduler", "preview", "web"):
        assert not any("docker.sock" in str(volume) for volume in services[name].get("volumes", []))
    assert all(str(volume).endswith(":ro") for volume in services["preview"]["volumes"])
    assert "studio_db:/var/lib/postgresql/data" in compose


def test_build_context_excludes_local_data_and_credentials():
    excluded = (ROOT / ".dockerignore").read_text().splitlines()
    for pattern in (".git", ".venv", "studio-data", "tmp", ".env", ".env.*", "**/node_modules"):
        assert pattern in excluded


def test_local_docker_ports_and_volumes():
    config = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    for name in ("api", "web"):
        assert all(
            isinstance(port, dict) and port.get("host_ip") == "127.0.0.1" for port in config["services"][name]["ports"]
        )
    data = config["x-studio"]["volumes"][0]
    host, _, inside = data.partition("}:")
    assert host + "}" == inside, "data must be bind-mounted at the same path for sibling CLI containers"
    assert "studio_db:/var/lib/postgresql/data" in config["services"]["db"]["volumes"]
    assert ".studio-runtime.sh" in (ROOT / ".dockerignore").read_text().splitlines()
