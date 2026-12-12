import json

from studio_adapters.registry import get_adapter


def test_exited_process_cannot_be_running_from_stale_receipt(tmp_path):
    (tmp_path / "RUN.json").write_text(
        json.dumps({"status": "RUNNING", "active_stage": "fibres", "stages": {}, "config": {}})
    )
    observed = get_adapter("wf.run").observe(tmp_path, {"status": "EXITED"})
    assert observed.execution_state == "EXITED"
