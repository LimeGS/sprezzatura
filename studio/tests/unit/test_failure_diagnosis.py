from __future__ import annotations

from pathlib import Path

from studio_api.services.failure import diagnose_failure


def test_stderr_tail_explains_a_command_without_an_event_log(tmp_path: Path):
    stderr = tmp_path / "stderr.log"
    stderr.write_text("noise\n" * 50 + "sprezzatura: io error: cannot write sweep field: /x: Input/output error\n")
    found = diagnose_failure(tmp_path / "missing", str(stderr), 1)
    assert found["source"] == "stderr"
    assert found["message"].endswith("Input/output error")
    assert found["message"].count("\n") <= 19


def test_a_kill_signal_is_named_when_nothing_else_is_known(tmp_path: Path):
    found = diagnose_failure(tmp_path / "missing", None, -9)
    assert "SIGKILL" in found["message"] and "out-of-memory" in found["message"]


def test_a_crash_record_without_an_error_names_the_signal(tmp_path: Path):
    output = tmp_path / "run"
    Path(f"{output}.events.jsonl").write_text(
        '{"attempt":1,"event":"run.start"}\n{"attempt":1,"event":"crash","signal":11}\n'
    )
    assert "SIGSEGV" in diagnose_failure(output, None, -11)["message"]


def test_only_the_latest_attempt_counts(tmp_path: Path):
    output = tmp_path / "run"
    Path(f"{output}.events.jsonl").write_text(
        '{"attempt":1,"event":"error","message":"old"}\n{"attempt":2,"event":"run.start"}\n'
    )
    assert diagnose_failure(output, None, 1) is None
