"""The administrative CLI runs without importing science or model packages."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_help_status_and_json_without_site_packages(tmp_path):
    package = Path(__file__).resolve().parents[1] / "src"
    run = tmp_path / "RUN.json"
    state = {"status": "PAUSED", "config": {}}
    run.write_text(json.dumps(state))
    env = dict(os.environ, PYTHONPATH=str(package))

    def call(*args):
        return subprocess.check_output(
            [sys.executable, "-S", *args], env=env, cwd=tmp_path, text=True
        )

    assert "usage:" in call("-m", "winding_field", "--help")
    assert json.loads(call("-m", "winding_field", "status", str(tmp_path))) == state
    snippet = "from winding_field.cli_settings import read_settings; print(read_settings('RUN.json')['status'])"
    assert call("-c", snippet).strip() == "PAUSED"


def test_stage_selection_avoids_unused_model_dependencies(monkeypatch):
    from winding_field import workflow

    optional = {"avf-spline-generator", "numba", "dynamic-network-architectures"}
    version = workflow.importlib.metadata.version

    def unavailable(name):
        if name in optional:
            raise workflow.importlib.metadata.PackageNotFoundError(name)
        return version(name)

    monkeypatch.setattr(workflow.importlib.metadata, "version", unavailable)
    assert len(workflow.implementation_sha()) == 64
    config = {"prediction": "qual-v2"}
    assert workflow.stage_dependencies("field", config) == {}
    assert workflow.stage_dependencies("fibres", dict(config, fibres="input.afv")) == {}
    with pytest.raises(ValueError, match="dynamic-network-architectures"):
        workflow.stage_dependencies("prepare", config)
    with pytest.raises(ValueError, match="avf-spline-generator"):
        workflow.stage_dependencies("fibres", config)


def test_kernel_bytes_are_part_of_identity(tmp_path, monkeypatch):
    from winding_field import workflow

    monkeypatch.setattr(workflow, "__file__", str(tmp_path / "workflow.py"))
    kernel = tmp_path / "flattening/slim_cuda.cu"
    kernel.parent.mkdir()
    kernel.write_bytes(b"first")
    before = workflow.implementation_sha()
    kernel.write_bytes(b"second")
    assert workflow.implementation_sha() != before


def test_root_registry_covers_parser(monkeypatch):
    import argparse
    from winding_field import cli

    commands = set()
    original = argparse._SubParsersAction.add_parser

    def track(self, name, **kwargs):
        commands.add(name)
        return original(self, name, **kwargs)

    monkeypatch.setattr(argparse._SubParsersAction, "add_parser", track)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--help"])
    assert exit_info.value.code == 0
    assert commands == set(cli.COMMANDS) | set(cli.TOOLS) | {"prepared"}


def test_prepared_distribution_keeps_generation_and_yaml_optional():
    import tomllib
    from packaging.requirements import Requirement

    package = Path(__file__).resolve().parents[1] / "pyproject.toml"
    project = tomllib.loads(package.read_text())["project"]

    def names(requirements):
        return {Requirement(value).name.lower() for value in requirements}

    base = names(project["dependencies"])
    for extra, dependency in [
        ("yaml", "pyyaml"),
        ("models", "dynamic-network-architectures"),
        ("generation", "avf-spline-generator"),
    ]:
        assert dependency not in base
        assert dependency in names(project["optional-dependencies"][extra])
