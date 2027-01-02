"""Deployment must use the local C++ worker and isolated Python control plane."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_backend_builds_the_local_engine_and_locks_control_dependencies():
    dockerfile = (ROOT / "deploy/Dockerfile").read_text()
    assert "CLI_IMAGE" not in dockerfile and "winding-field-cli" not in dockerfile
    assert "COPY --from=engine_src engine" in dockerfile
    assert "sha256sum /build/sprezzatura" in dockerfile
    assert "worker --root" in dockerfile and "--queue pending" in dockerfile
    assert dockerfile.count("--require-hashes --only-binary :all:") == 2
    assert "profiles.py deploy control" in dockerfile and "profiles.py deploy preview" in dockerfile
    assert dockerfile.count("USER 10001:10001") == 3
    assert "STUDIO_CONTRACT_PATH=/app/cli-contract.snapshot.json" in dockerfile
    assert "COPY --chmod=0555 deploy/engine-entrypoint.sh" in dockerfile
    assert dockerfile.count("USER 10001:10001\nRUN /bin/sh /app/engine-entrypoint.sh") == 2
    assert "DOCKER_CLI" not in dockerfile
    assert "FROM python:3.12." in dockerfile
    (uv_version,) = re.findall(
        r'^UV_VERSION = "([^"]+)"$',
        (ROOT / "packages/contracts/studio_contracts/profiles.py").read_text(),
        re.MULTILINE,
    )
    assert re.search(
        rf"^FROM ghcr\.io/astral-sh/uv:{re.escape(uv_version)}@sha256:[a-f0-9]{{64}} AS uv$", dockerfile, re.MULTILINE
    )
    assert "studio_api.main, studio_scheduler.main" in dockerfile
    assert "import studio_preview.main" in dockerfile


def test_native_queue_is_private():
    compose = (ROOT / "docker-compose.yml").read_text()
    services = yaml.safe_load(compose)["services"]
    assert "CLI_IMAGE" not in compose and "docker.sock" not in compose
    assert re.match(r"^postgres:16-alpine@sha256:[a-f0-9]{64}$", services["db"]["image"])
    worker = services["worker"]
    assert worker["network_mode"] == "none" and worker["read_only"]
    assert worker["environment"] == {
        "STUDIO_DATA_ROOT": "${STUDIO_HOST_DATA_ROOT:-/srv/winding-field-studio/data}",
        "STUDIO_ENV": "${STUDIO_ENV:-dev}",
        "STUDIO_WORKER_NAME": "${STUDIO_WORKER_NAME:-native}",
    }
    for name in ("api", "worker", "preview", "scheduler"):
        assert services[name]["build"]["additional_contexts"]["engine_src"] == ".."
        assert services[name]["build"]["target"] == {"api": "control", "scheduler": "control"}.get(name, name)
    assert "STUDIO_DATABASE_URL" not in services["preview"]["environment"]
    assert "STUDIO_WORKER_TOKEN" not in services["preview"]["environment"]
    assert all(str(v).endswith(":ro") for v in services["preview"]["volumes"])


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
    assert host + "}" == inside, "data must be bind-mounted at the same path for native queue consumers"
    assert "studio_db:/var/lib/postgresql/data" in config["services"]["db"]["volumes"]
    assert ".studio-runtime.sh" in (ROOT / ".dockerignore").read_text().splitlines()


def test_trusted_proxy_wiring_in_compose_nginx_and_env_template():
    config = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    studio_env = config["x-studio"]["environment"]
    assert studio_env["STUDIO_TRUSTED_PROXY_IPS"] == "${STUDIO_TRUSTED_PROXY_IPS:-127.0.0.1,::1}"
    assert config["services"]["api"]["environment"]["STUDIO_TRUSTED_PROXY_IPS"] == (
        "${STUDIO_TRUSTED_PROXY_IPS:-127.0.0.1,::1}"
    )

    nginx_conf = (ROOT / "deploy/nginx.conf").read_text()
    assert "map $http_x_forwarded_proto $studio_forwarded_proto" in nginx_conf
    assert '"" $scheme;' in nginx_conf
    assert "proxy_set_header X-Forwarded-Proto $scheme;" not in nginx_conf
    assert nginx_conf.count("proxy_set_header X-Forwarded-Proto $studio_forwarded_proto;") == 3

    env_example = (ROOT / ".env.example").read_text()
    assert "# STUDIO_TRUSTED_PROXY_IPS=" in env_example
