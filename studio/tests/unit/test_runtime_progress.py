from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from studio_api.services.runtime_progress import parse


def payload(**overrides):
    return dict(
        dict(
            schema="runtime-progress-v1",
            attempt_id="attempt",
            pid=12,
            status="running",
            stage="field",
            phase="Solving",
            completed=10,
            total=100,
            unit="iterations",
            phase_started_at=100,
            activity_at=120,
            advanced_at=120,
            counters={},
            rate_per_second=1,
            eta_seconds=90,
        ),
        **overrides,
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"pid": True},
        {"pid": 0},
        {"pid": -1},
        {"completed": float("nan")},
        {"completed": 10**400},
        {"phase_started_at": 10**400},
        {"total": 9},
        {"phase_started_at": 121},
        {"activity_at": 1000},
        {"advanced_at": 99},
        {"unit": "x" * 41},
        {"attempt_id": "old"},
    ],
)
def test_rejects_invalid_sidecar(changes):
    assert parse(payload(**changes), SimpleNamespace(id="attempt", process_identity={}), 125) is None


def test_attempt_timestamp_rejects_prelaunch_report():
    attempt = SimpleNamespace(id="attempt", process_identity={}, created_at=datetime.fromtimestamp(200, timezone.utc))
    assert parse(payload(), attempt, 205) is None


def test_exited_elapsed_freezes_and_eta_cannot_outlive_attempt():
    attempt = SimpleNamespace(id="attempt", process_identity={}, state="EXITED")
    result = parse(payload(status="exited"), attempt, 1000)
    assert result["elapsed_seconds"] == 20 and result["eta_seconds"] is None
    result = parse(payload(), attempt, 125)
    assert result["eta_seconds"] is None


def test_zero_total_and_unknown_total_are_not_divided():
    attempt = SimpleNamespace(id="attempt", process_identity={})
    assert parse(payload(completed=0, total=0, advanced_at=None), attempt, 125)["eta_seconds"] is None
    assert parse(payload(total=None), attempt, 125)["eta_seconds"] is None


def test_huge_optional_numeric_fields_are_omitted_without_crashing():
    attempt = SimpleNamespace(id="attempt", process_identity={})
    result = parse(payload(counters={"hostile": 10**400}, rate_per_second=10**400, eta_seconds=10**400), attempt, 125)
    assert result["counters"] == {} and result["eta_seconds"] is None


def test_container_attempt_accepts_namespaced_pid_but_host_attempt_does_not():
    host = SimpleNamespace(id="attempt", process_identity={"pid": 4242})
    container = SimpleNamespace(id="attempt", process_identity={"pid": 4242, "container": "studio-attempt-attempt"})
    assert parse(payload(pid=7), host, 125) is None
    assert parse(payload(pid=7), container, 125)["stage"] == "field"
