"""Studio deployment checks that do not need Docker, GPUs or network access."""

import json
import re
from pathlib import Path

import pytest
import yaml
from studio_adapters.base import OperationAdapter
from studio_adapters.generic import compile_parameters, validate_parameters
from studio_contracts import candidate, profiles

ROOT = Path(__file__).resolve().parents[2]


def test_frozen_requirements_and_selected_modules(tmp_path):
    identity = {"variant": "cuda", "studio": profiles.export(ROOT, tmp_path)}
    (tmp_path / "runtime.lock.json").write_text(json.dumps(identity))
    (tmp_path / "cli-contract.snapshot.json").write_text(json.dumps({"runtime_identity": identity}))
    expected = {
        "worker": {"studio-worker"},
        "control": {"studio-api", "studio-scheduler"},
        "preview": {"studio-preview"},
    }
    for role, commands in expected.items():
        profiles.check(ROOT, tmp_path, role)
        requirements = tmp_path / f"{role}.txt"
        data = requirements.read_text()
        names = set(re.findall(r"^([\w.-]+)==", data, re.MULTILINE))
        assert profiles.ROOTS[role] <= names
        assert "--hash=sha256:" in data
        assert not names.intersection({"torch", "zarr", "pytest", "ruff", "winding-field-studio", "winding-field"})
        if role == "worker":
            assert names.isdisjoint({"fastapi", "sqlalchemy", "numpy", "pillow", "psycopg"})
        packages, scripts = tmp_path / role / "packages", tmp_path / role / "bin"
        packages.mkdir(parents=True)
        scripts.mkdir()
        profiles.install(ROOT, role, packages, scripts)
        assert {f.name for f in scripts.iterdir()} == commands
        assert (packages / "studio_contracts/snapshot.py").is_file()
        assert (packages / "studio_contracts/coverage.py").is_file() == (role != "worker")
        assert (packages / "studio_contracts/preview_identity.py").is_file() == (role in ("worker", "preview"))
        assert (packages / "studio_contracts/files.py").is_file() == (role != "worker")
        assert (packages / "studio_contracts/backup.py").is_file() == (role == "control")
        assert (packages / "studio_api").exists() == (role == "control")
        assert (packages / "studio_science").exists() == (role == "preview")
        assert (packages / "studio_worker").exists() == (role == "worker")
        assert (packages / "studio_api/public_scans.json").is_file() == (role == "control")
        requirements.write_text(data + "# drift")
        with pytest.raises(ValueError, match="requirements drift"):
            profiles.check(ROOT, tmp_path, role)
        requirements.write_text(data)
    identity["studio"]["inputs"] = "stale"
    (tmp_path / "runtime.lock.json").write_text(json.dumps(identity))
    (tmp_path / "cli-contract.snapshot.json").write_text(json.dumps({"runtime_identity": identity}))
    with pytest.raises(ValueError, match="inputs changed"):
        profiles.check(ROOT, tmp_path, "worker")


@pytest.mark.parametrize(
    "key",
    [
        "image",
        "target",
        "worker",
        "preview",
        "socket",
        "mode",
        "contract",
        "backend",
        "root",
        "bind",
        "readonly",
        "socket-target",
        "web-socket",
    ],
)
def test_resolved_compose_drift(key):
    source = (ROOT / "docker-compose.yml").read_text()
    config = yaml.safe_load(
        source.replace("${STUDIO_HOST_DATA_ROOT:-/srv/winding-field-studio/data}", "/srv/test data")
    )
    services = config["services"]
    for service in services.values():
        volumes = []
        for volume in service.get("volumes", []):
            src, target, *flags = volume.split(":")
            volumes.append(
                {
                    "type": "bind" if src.startswith("/") else "volume",
                    "source": src,
                    "target": target,
                    "read_only": "ro" in flags,
                }
            )
        service["volumes"] = volumes
    identity = {}
    candidate.check_compose(config, identity)
    if key == "image":
        services["api"]["image"] = services["preview"]["image"]
    elif key == "target":
        services["worker"]["build"]["target"] = "control"
    elif key == "socket":
        services["scheduler"]["volumes"].append({"source": "/var/run/docker.sock"})
    elif key == "root":
        services["preview"]["environment"]["STUDIO_DATA_ROOT"] = "/data"
    elif key == "bind":
        services["worker"]["volumes"][0]["source"] = "/other"
    elif key == "readonly":
        services["preview"]["volumes"][0]["read_only"] = False
    elif key == "socket-target":
        services["worker"]["volumes"].append({"target": "/var/run/docker.sock"})
    elif key == "web-socket":
        services["web"]["volumes"].append({"source": "/var/run/docker.sock"})
    elif key == "mode":
        services["worker"]["environment"].pop("STUDIO_ENV")
    elif key == "contract":
        services["worker"]["environment"]["STUDIO_CONTRACT_PATH"] = "/tmp/untrusted.json"
    elif key == "backend":
        services["preview"]["environment"]["WINDING_SLIM_BACKEND"] = "cpu"
    elif key == "worker":
        services["worker"]["environment"]["STUDIO_WORKER_CONTAINER_IMAGE"] = "old"
    else:
        services["preview"]["environment"]["STUDIO_CLI_IMAGE"] = "old"
    with pytest.raises(ValueError):
        candidate.check_compose(config, identity)


@pytest.mark.parametrize("name", ["build", "resume", "verify"])
def test_host_only_prepared_options_are_blocked_before_launch(name):
    parameters = {"engine": {"choices": ["native", "python"]}, "native_workers": {"type": "int"}}
    adapter = OperationAdapter({"operation_id": f"wf.prepared_{name}", "parameters": parameters})
    for request in ({}, {"engine": "python"}):
        assert not validate_parameters(adapter, request).errors
    for request in ({"engine": "native"}, {"native_workers": 2}):
        assert "NATIVE_ENGINE_UNAVAILABLE" in {e.code for e in validate_parameters(adapter, request).errors}
        with pytest.raises(ValueError, match="host-only"):
            compile_parameters(adapter, request, "test")
