"""The API host runs no science: no CLI runtime, no scientific package, no data decoding.

Scientific code lives in ``studio_science`` and runs only in the science service
inside the pinned CLI image; the API reaches it through ``services.science``.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
API = ROOT / "services" / "api" / "studio_api"
# Inventory (array headers, image size) and display re-encoding stay on the host.
NUMPY_ALLOWED = {"storage.py"}


def _imports(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def test_api_never_imports_scientific_code_or_starts_processes():
    offenders = []
    for path in sorted(API.rglob("*.py")):
        imports = _imports(path)
        for forbidden in ("studio_science", "winding_field", "vc_reader", "torch", "zarr", "numcodecs", "subprocess"):
            if forbidden in imports:
                offenders.append(f"{path.relative_to(ROOT)} imports {forbidden}")
        if "numpy" in imports and path.name not in NUMPY_ALLOWED:
            offenders.append(f"{path.relative_to(ROOT)} imports numpy")
        if "WINDING_FIELD_CLI" in path.read_text():
            offenders.append(f"{path.relative_to(ROOT)} reads a host CLI path")
    assert offenders == []


def test_compiled_argv_never_freezes_a_host_interpreter(monkeypatch):
    from studio_adapters import generic

    monkeypatch.setenv("WINDING_FIELD_CLI_PYTHON", "/host/venv/bin/python")
    monkeypatch.setenv("WINDING_FIELD_CLI_BIN", "/host/venv/bin/winding-field")

    class Adapter:
        contract = {"execution": "module", "module": "winding_field"}

    assert generic._executable(Adapter()) == ["python", "-m", "winding_field"]
    Adapter.contract = {"execution": "console"}
    assert generic._executable(Adapter()) == ["winding-field"]


def test_every_science_function_is_registered_and_importable():
    from studio_science import REGISTRY, resolve

    for name in REGISTRY:
        function, _binary = resolve(name)
        assert callable(function), name
