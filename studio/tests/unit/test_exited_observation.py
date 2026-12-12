import json

import pytest
from studio_adapters.registry import get_adapter


def test_exited_process_cannot_be_running_from_stale_receipt(tmp_path):
    (tmp_path / "RUN.json").write_text(
        json.dumps({"status": "RUNNING", "active_stage": "fibres", "stages": {}, "config": {}})
    )
    observed = get_adapter("wf.run").observe(tmp_path, {"status": "EXITED"})
    assert observed.execution_state == "EXITED"


@pytest.mark.parametrize("payload", [{}, ["not", "a", "receipt"], "invalid", None])
def test_unknown_run_receipt_is_preserved_but_does_not_publish(tmp_path, payload):
    (tmp_path / "RUN.json").write_text(json.dumps(payload))
    observed = get_adapter("wf.demo").observe(tmp_path, {"status": "EXITED"})
    assert observed.publication_state == "UNVERIFIED"
    assert observed.execution_state == "EXITED"
    assert observed.numerical_state == "UNMEASURED"
    (item,) = observed.publications
    assert not item.verified
    assert item.raw_interpretation["payload"] == payload


@pytest.mark.parametrize(
    ("filename", "payload"),
    [
        ("RUN.json", {"status": [], "config": {}, "stages": {}}),
        ("RUN.json", {"status": "COMPLETE", "config": {}, "stages": ["field"]}),
        ("RUN.json", {"status": "COMPLETE", "config": [], "stages": {}}),
        ("FIELD.json", {"status": {}, "geometry": {}}),
        ("FIELD.json", {"status": "FIELD_READY", "geometry": "invalid"}),
    ],
)
def test_invalid_receipt_shapes_cannot_set_state(tmp_path, filename, payload):
    (tmp_path / filename).write_text(json.dumps(payload))
    result = get_adapter("wf.demo").observe(tmp_path, {"status": "EXITED"})
    assert result.execution_state == "EXITED"
    assert result.publication_state == "UNVERIFIED"
    assert result.numerical_state == "UNMEASURED"
    assert result.publications[0].raw_interpretation["payload"] == payload


def test_status_only_diagnostic_cannot_complete_a_run(tmp_path):
    from studio_api.services.artifacts import _run_state

    (tmp_path / "RUN.json").write_text(json.dumps({"status": "COMPLETE"}))
    result = get_adapter("wf.demo").observe(tmp_path, {"status": "EXITED"})
    assert result.execution_state == "COMPLETE"
    assert result.publication_state == "UNVERIFIED"
    assert _run_state(result, 0) == "EXITED_NO_RECEIPT"
