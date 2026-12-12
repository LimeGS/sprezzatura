"""Field continuation: the in-image check and the API-side sweep validation."""

import json
import os
import subprocess
import sys

import pytest


def _fake_cli(tmp_path, sha="original"):
    package = tmp_path / "winding_field"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "workflow.py").write_text(
        "def run(config, resume=False, until=None, field_sweeps=None, offline=False):\n"
        "    raise AssertionError('the check never runs the solver')\n"
        f"def implementation_sha(): return {sha!r}\n"
    )
    (package / "field_budget.py").write_text("def effective_budget(field, sweeps): return sweeps * 2\n")


def _check(tmp_path, root):
    from studio_science import continuation_check

    return subprocess.run(
        [sys.executable, continuation_check.__file__, "--run", str(root)],
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
    )


def test_check_reports_the_effective_budget_without_running_the_solver(tmp_path):
    _fake_cli(tmp_path)
    root = tmp_path / "output"
    root.mkdir()
    config = dict(output=str(root), sweeps=4, dtype="float64", bounded_preparation=True)
    (root / "RUN.json").write_text(json.dumps(dict(config=config, implementation_sha256="original")))
    result = _check(tmp_path, root)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"budget": 8}
    assert json.loads((root / "RUN.json").read_text())["config"] == config


def test_check_rejects_changed_scientific_identity(tmp_path):
    _fake_cli(tmp_path, sha="changed")
    (tmp_path / "RUN.json").write_text(
        json.dumps(
            dict(config={"output": str(tmp_path), "bounded_preparation": True}, implementation_sha256="original")
        )
    )
    result = _check(tmp_path, tmp_path)
    assert result.returncode != 0 and "Scientific implementation differs" in result.stderr


@pytest.mark.parametrize("additional", [True, 0, -1, 1.5, "4", 2**20, None])
def test_additional_sweeps_rejects_invalid_counts(additional):
    from studio_api.errors import ApiError
    from studio_api.services.field_continue import validate_additional

    with pytest.raises(ApiError):
        validate_additional(additional)
