import json

import pytest
from studio_adapters.publications import observe_workspace


@pytest.mark.parametrize("global_converged", [True, False, None])
def test_completed_approximation_is_not_execution_failure(tmp_path, global_converged):
    (tmp_path / "RUN.json").write_text(json.dumps({"status": "COMPLETE"}))
    field = {"status": "FIELD_READY", "solver": {"local_solves_converged": False, "nonconverged_solves": 4}}
    (tmp_path / "FIELD.json").write_text(json.dumps(field))
    if global_converged is not None:
        (tmp_path / "GLOBAL_RESIDUAL.json").write_text(json.dumps({"global_converged": global_converged}))
    result = observe_workspace(tmp_path, None, {})
    assert result.execution_state == "COMPLETE"
    assert result.numerical_state == "NOT_CONVERGED"
    assert result.receipts["field"]["solver"]["nonconverged_solves"] == 4
    assert result.progress["field"]["global_converged"] is global_converged


def test_failed_local_solve_retains_diagnostics_without_field(tmp_path):
    (tmp_path / "RUN.json").write_text(json.dumps({"status": "FAILED"}))
    (tmp_path / "field").mkdir()
    diagnostic = {"sweep": 1, "block": 0, "solver": {"reason": "maxiter", "iterations": 50, "relative_residual": 0.1}}
    (tmp_path / "field/STATUS.json").write_text(
        json.dumps({"status": "FAILED", "local_solves_converged": False, "failed_solve": diagnostic})
    )
    result = observe_workspace(tmp_path, None, {})
    assert result.execution_state == "FAILED"
    assert result.numerical_state == "NOT_CONVERGED"
    assert result.progress["field"]["failed_solve"] == diagnostic


def test_legacy_field_does_not_infer_local_convergence(tmp_path):
    (tmp_path / "FIELD.json").write_text('{"status":"FIELD_READY"}')
    result = observe_workspace(tmp_path, None, {})
    assert result.numerical_state == "RECORDED"
