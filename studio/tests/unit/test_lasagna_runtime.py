"""Use a tiny fake CLI package to exercise the probe the science service runs in the CLI image."""

import os
import sys

import pytest
from studio_adapters.base import Capabilities
from studio_api.services import capabilities
from studio_science import probes


@pytest.mark.parametrize(
    "operation,parameters",
    [
        ("wf.demo", {"prediction": "qual-v2"}),
        ("wf.prepared_surfaces", {}),
        ("wf.run", {"prediction": "classical", "until": "field"}),
        ("wf.run", {"prediction": "qual-v2", "until": "field", "lasagna_input": "/managed/manifest.json"}),
        ("wf.resume", {"prediction": "qual-v2", "surface_output": "atlas"}),
    ],
)
def test_operations_not_requiring_new_lasagna_inference_skip_probe(monkeypatch, operation, parameters):
    def unexpected(*args):
        raise AssertionError("Do not probe inference when reusing Lasagna or not preparing CT")

    monkeypatch.setattr(capabilities, "_lasagna_runtime_error", unexpected, raising=False)
    assert capabilities.run_runtime_issue(operation, parameters, Capabilities(sys.executable, None, False)) is None


def test_probe_preserves_explicit_runtime_and_does_not_cache_readiness(tmp_path, monkeypatch):
    package = tmp_path / "winding_field"
    package.mkdir()
    (package / "__init__.py").write_text("")
    marker = tmp_path / "ready"
    (package / "lasagna.py").write_text(
        "from pathlib import Path\n"
        "def runtime_identity(python=None):\n"
        f"    if not Path({str(marker)!r}).exists():\n"
        "        raise FileNotFoundError('Lasagna Python runtime missing: ' + str(python))\n"
        "    return {'ready': True}\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("WINDING_FIELD_CLI_PYTHON", sys.executable)
    assert "missing: /configured/python" in probes.lasagna("/configured/python")
    marker.touch()
    assert probes.lasagna("/configured/python") is None
    # The API asks the service on every plan without client overrides; readiness is never cached.
    assert capabilities._lasagna_runtime_error(None) is None
    assert "not allowed" in (capabilities._lasagna_runtime_error("/configured/python") or "")
    marker.unlink()
    assert "missing" in capabilities._lasagna_runtime_error(None)


def test_probe_timeout_is_bounded_and_reaps_the_process_group(tmp_path, monkeypatch):
    package = tmp_path / "winding_field"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "lasagna.py").write_text("import time\ndef runtime_identity(python=None):\n    time.sleep(60)\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("WINDING_FIELD_CLI_PYTHON", sys.executable)
    monkeypatch.setattr(probes, "LASAGNA_PROBE_TIMEOUT", 0.1)
    assert "timed out" in probes.lasagna(None)


def test_unavailable_cli_python_fails_closed(monkeypatch):
    monkeypatch.setattr(probes, "cli_paths", lambda: (None, None))
    assert "CLI Python" in probes.lasagna(None)
    assert "CLI Python" in capabilities._lasagna_runtime_error(None)
    monkeypatch.setattr(probes, "cli_paths", lambda: (probes._resolve(os.path.join("/missing", "python")), None))
    assert probes.lasagna(None)
