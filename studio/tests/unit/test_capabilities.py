"""Accelerator badges report the API host, not the build-time contract snapshot."""

from __future__ import annotations

import sys

import pytest
from studio_api.services.capabilities import accelerators_from


def test_linux_gpu_host_reports_cuda_present_and_mps_absent():
    accelerators = accelerators_from(
        ["NVIDIA GeForce GTX 1660", "NVIDIA GeForce GTX 1660"],
        ("2.15.0+cpu", False, False),
        system="Linux",
        machine="x86_64",
    )

    assert accelerators["cuda"]["available"] is False
    assert accelerators["cuda"]["qualified"] is False
    assert accelerators["cuda"]["devices"] == ["NVIDIA GeForce GTX 1660", "NVIDIA GeForce GTX 1660"]
    assert "2× NVIDIA GeForce GTX 1660" in accelerators["cuda"]["reason"]
    assert "CUDA disabled" in accelerators["cuda"]["reason"]
    assert accelerators["mps"]["available"] is False
    assert accelerators["cpu"]["available"] is True


def test_host_without_gpu_reports_cuda_absent():
    accelerators = accelerators_from([], None, system="Linux", machine="x86_64")

    assert accelerators["cuda"]["available"] is False
    assert "no NVIDIA device" in accelerators["cuda"]["reason"]


def test_apple_silicon_host_reports_mps_and_no_cuda():
    accelerators = accelerators_from([], ("2.15.0", False, True), system="Darwin", machine="arm64")

    assert accelerators["mps"]["available"] is True
    assert accelerators["cuda"]["available"] is False


def test_unknown_apple_runtime_does_not_claim_mps_works():
    accelerators = accelerators_from([], None, system="Darwin", machine="arm64")
    assert accelerators["mps"]["available"] is False


@pytest.mark.parametrize("version,ready", [(1, False), (2, True)])
def test_stream_contract_probe_survives_python_optimization(monkeypatch, version, ready):
    from studio_science import probes

    run = probes.subprocess.run
    prefix = f"""import sys,types
for name in ('vc_reader', 'vc_reader.reader', 'vc_reader.reader.disk_cache', 'winding_field', 'winding_field.lasagna_input'):
    sys.modules[name]=types.ModuleType(name)
sys.modules['vc_reader']._reader=object()
sys.modules['vc_reader.reader.disk_cache'].disk_budget=lambda: None
sys.modules['winding_field.lasagna_input'].LasagnaInput=type('LasagnaInput',(),{{'stream_contract_version':{version}}})
"""

    def emulated_runtime(command, **kwargs):
        return run([*command[:2], prefix + command[2]], **kwargs)

    monkeypatch.setenv("PYTHONOPTIMIZE", "1")
    monkeypatch.setattr(probes.subprocess, "run", emulated_runtime)
    assert probes._vc_reader_ready(sys.executable) is ready


def test_api_capabilities_come_from_the_cli_image_probe(monkeypatch):
    from studio_api.services import capabilities

    monkeypatch.setattr(
        capabilities,
        "runtime",
        lambda: {
            "python_executable": "/opt/winding-field/bin/python",
            "cli_executable": "/opt/winding-field/bin/winding-field",
            "torch": ["2.5.1+cu121", True, False],
            "vc_reader": True,
            "gpus": ["NVIDIA GeForce GTX 1660"],
            "native_tools": {"nvcc": None},
            "system": "Linux",
            "machine": "x86_64",
        },
    )
    accelerators = capabilities.host_accelerators()
    assert accelerators["cuda"]["available"] is True
    assert accelerators["cuda"]["devices"] == ["NVIDIA GeForce GTX 1660"]
    assert capabilities.vc_reader_ready() is True


def test_unreachable_science_service_reads_as_no_runtime(monkeypatch):
    from studio_api.errors import ApiError
    from studio_api.services import capabilities

    def down(*args, **kwargs):
        raise ApiError(503, "SCIENCE_SERVICE_UNAVAILABLE", "down")

    monkeypatch.setattr(capabilities.science, "call", down)
    assert capabilities.runtime() == {}
    assert capabilities.vc_reader_ready() is False
    assert capabilities.host_accelerators()["cuda"]["available"] is False


@pytest.mark.parametrize(
    ("operation", "parameters", "required"),
    [
        ("wf.run", {"surface_output": "native", "flattening_method": "slim", "until": "render"}, True),
        ("wf.run", {"surface_output": "native", "flattening_method": "slim", "until": "field"}, False),
        ("wf.run", {"surface_output": "atlas", "flattening_method": "default"}, False),
        ("wf.export_sheets", {"flattening_solver": "lscm", "scope": "sheet"}, False),
        ("wf.scroll_render_ct", {"flattening_method": "default"}, False),
        ("wf.scroll_render_ct", {}, True),
        ("wf.export_sheets", {}, True),
    ],
)
def test_cuda_slim_preflight_checks_only_routes_that_execute_it(monkeypatch, operation, parameters, required):
    from studio_api.services import capabilities

    monkeypatch.setattr(capabilities, "runtime", lambda: {"flatboi": "/historical/AppRun", "torch": ["2", True, False]})
    issue = capabilities.flattening_runtime_issue(operation, parameters)
    assert (issue.code if issue else None) == ("FLATTEN_RUNTIME_UNAVAILABLE" if required else None)


def test_cuda_slim_disabled_without_cli_environment():
    from studio_science import probes

    assert probes._cuda_slim(None) is None
    assert probes._cuda_slim("/missing/cli/python") is None


@pytest.mark.parametrize(
    ("parameters", "code"),
    [
        ({"stages": "ct", "scope": "sheet", "flattening_solver": "slim"}, None),
        ({"stages": "uv"}, "FLATTEN_BACKEND_UNSUPPORTED"),
        ({"stages": "uv", "scope": "sheet", "flattening_solver": "lscm"}, None),
        ({"stages": "uv", "scope": "sheet", "flattening_solver": "slim"}, "FLATTEN_BACKEND_UNSUPPORTED"),
    ],
)
def test_cpu_matrix_uv_and_render_only_admission(monkeypatch, parameters, code):
    from studio_api.services import capabilities

    def unexpected():
        pytest.fail("matrix stages must not run the native CUDA solver")

    monkeypatch.setattr(capabilities, "cuda_slim_sha256", unexpected)
    issue = capabilities.flattening_runtime_issue("wf.export_sheets", parameters)
    assert (issue.code if issue else None) == code


@pytest.mark.parametrize(
    "settings,code",
    [
        ({}, "FLATTEN_RUNTIME_UNAVAILABLE"),
        ({"flattening_solver": "slim", "scope": "sheet"}, "FLATTEN_BACKEND_UNSUPPORTED"),
        ({"flattening_solver": []}, "FLATTEN_CONFIG_UNAVAILABLE"),
        ({"stages": "invalid"}, "FLATTEN_CONFIG_UNAVAILABLE"),
        ({"flattening_solver": "lscm", "scope": "sheet"}, None),
    ],
)
def test_chained_export_validates_uploaded_cli_route(monkeypatch, settings, code):
    from studio_api.services import capabilities

    def read(name, path):
        assert name == "probe.flatten_settings" and path == "/managed/settings.yaml"
        return settings

    monkeypatch.setattr(capabilities.science, "call", read)
    monkeypatch.setattr(capabilities, "cuda_slim_sha256", lambda: None)
    issue, sha = capabilities.flattening_runtime(
        "wf.prepared_mesh", {"then_flatten": "/out", "flatten_cli_config": "/managed/settings.yaml"}
    )
    assert (issue.code if issue else None) == code and sha is None


@pytest.mark.parametrize("operation", ["wf.surface_export", "wf.surface_atlas", "wf.surface_probe"])
def test_historical_surface_apprun_cannot_be_launched_in_studio(operation):
    from studio_api.services import capabilities

    issue = capabilities.flattening_runtime_issue(operation, {"app_run": "/managed/AppRun"})
    assert issue.code == "FLATTEN_BACKEND_UNSUPPORTED"
    assert capabilities.flattening_runtime_issue("wf.surface_export", {}) is None
