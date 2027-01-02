"""Unit tests for AuditEvent-recency ordering and bounded server-side filtering in list_engine_runs."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sprezzatura.worker import QueueError
from studio_api.db import SessionLocal
from studio_api.models import AuditEvent
from studio_api.routers import engine as engine_router
from studio_api.services.engine import project_dir
from studio_api.settings import settings


@pytest.fixture(autouse=True)
def _enable_engine(client, monkeypatch):
    monkeypatch.setattr(settings(), "engine_sha256", "a" * 64)
    (settings().data_root / "engine").mkdir(mode=0o700, exist_ok=True)


class _FakeQueue:
    def __init__(self, statuses: dict[str, dict | Exception]) -> None:
        self._statuses = statuses
        self.calls: list[str] = []

    def status(self, run_dir):
        run_id = run_dir.name
        self.calls.append(run_id)
        entry = self._statuses[run_id]
        if isinstance(entry, Exception):
            raise entry
        return entry


def _seed_runs(project_id: str, specs: list[tuple[str, str, str, str, datetime]]) -> _FakeQueue:
    """Create AuditEvent rows and current.json markers for fake native runs.

    Each spec is ``(run_id, status, operation, command, created_at)``.
    """
    folder = project_dir(project_id)
    statuses: dict[str, dict | Exception] = {}
    with SessionLocal() as session:
        for idx, (run_id, status, operation, command, created_at) in enumerate(specs, start=1):
            run_path = folder / run_id
            run_path.mkdir(parents=True, exist_ok=True)
            (run_path / "current.json").write_text("{}")
            attempt_id = f"{idx:032x}"
            if status == "INVALID_RECEIPT":
                statuses[run_id] = QueueError("ENGINE_RECEIPT", "corrupt receipt")
            else:
                statuses[run_id] = {
                    "run_id": run_id,
                    "operation": operation,
                    "command": command,
                    "status": status,
                    "attempt_id": attempt_id,
                }
            session.add(
                AuditEvent(
                    project_id=project_id,
                    actor="dev",
                    action="engine.submit",
                    object_type="engine_run",
                    object_id=run_id,
                    detail={"attempt_id": attempt_id, "command": command},
                    correlation_id=f"corr-{idx}",
                    created_at=created_at,
                )
            )
        session.commit()
    return _FakeQueue(statuses)


def test_list_engine_runs_orders_by_latest_audit_event_and_includes_submitted_at(
    client, headers, project_id, monkeypatch
):
    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    # Lexicographically reversed UUIDv4-style hex IDs: oldest has 'ff...', newest has '00...'.
    oldest = "f" * 32
    middle = "8" * 32
    newest = "0" * 32
    invalid = "a" * 32

    fake_queue = _seed_runs(
        project_id,
        [
            (oldest, "SUCCEEDED", "run", "run", base),
            (middle, "RUNNING", "flatten", "flatten", base + timedelta(minutes=5)),
            (invalid, "INVALID_RECEIPT", "mesh", "mesh", base + timedelta(minutes=10)),
            (newest, "STOP_REQUESTED", "extract-sheet", "extract-sheet", base + timedelta(minutes=15)),
        ],
    )
    # Re-submit a second attempt on `oldest` so its latest AuditEvent.id is newest overall.
    resubmit_time = base + timedelta(minutes=20)
    with SessionLocal() as session:
        session.add(
            AuditEvent(
                project_id=project_id,
                actor="dev",
                action="engine.submit",
                object_type="engine_run",
                object_id=oldest,
                detail={"attempt_id": "b" * 32, "command": "run"},
                correlation_id="corr-resubmit",
                created_at=resubmit_time,
            )
        )
        session.commit()

    monkeypatch.setattr(engine_router, "queue", lambda: fake_queue)

    resp = client.get(f"/v1/projects/{project_id}/engine/runs", headers=headers)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert [item["run_id"] for item in body["runs"]] == [oldest, newest, invalid, middle]
    assert body["next_cursor"] is None
    for item in body["runs"]:
        assert isinstance(item["submitted_at"], str) and len(item["submitted_at"]) >= 19
    assert body["runs"][0]["submitted_at"].startswith("2026-06-01T12:20:00")
    assert body["runs"][2] == {
        "run_id": invalid,
        "status": "INVALID_RECEIPT",
        "submitted_at": body["runs"][2]["submitted_at"],
    }


def test_list_engine_runs_paginates_newest_first_and_rejects_unknown_cursor(client, headers, project_id, monkeypatch):
    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    run_ids = [f"{i:032x}" for i in (9, 2, 7, 1, 5)]
    fake_queue = _seed_runs(
        project_id,
        [(rid, "SUCCEEDED", "run", "run", base + timedelta(minutes=idx)) for idx, rid in enumerate(run_ids)],
    )
    monkeypatch.setattr(engine_router, "queue", lambda: fake_queue)

    collected: list[str] = []
    cursor: str | None = None
    while True:
        params: dict[str, object] = {"limit": 2}
        if cursor:
            params["cursor"] = cursor
        resp = client.get(f"/v1/projects/{project_id}/engine/runs", headers=headers, params=params)
        assert resp.status_code == 200, resp.text
        data = resp.json()
        collected.extend(item["run_id"] for item in data["runs"])
        cursor = data["next_cursor"]
        if not cursor:
            break

    assert collected == list(reversed(run_ids))

    bad = client.get(f"/v1/projects/{project_id}/engine/runs", headers=headers, params={"cursor": "d" * 32})
    assert bad.status_code in {400, 422}


def test_list_engine_runs_filters_by_status_and_query_across_pages(client, headers, project_id, monkeypatch):
    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    specs = [
        ("1" * 32, "SUCCEEDED", "extract-sheet", "extract-sheet", base),
        ("2" * 32, "FAILED", "run", "run", base + timedelta(minutes=1)),
        ("3" * 32, "AUDIT_FAILED", "run", "run", base + timedelta(minutes=2)),
        ("4" * 32, "SUCCEEDED", "flatten", "flatten", base + timedelta(minutes=3)),
        ("5" * 32, "INVALID_RECEIPT", "mesh", "mesh", base + timedelta(minutes=4)),
        ("6" * 32, "SUCCEEDED", "extract-sheet", "extract-sheet", base + timedelta(minutes=5)),
    ]
    fake_queue = _seed_runs(project_id, specs)
    monkeypatch.setattr(engine_router, "queue", lambda: fake_queue)

    # Filter Completed -> SUCCEEDED across pages with limit=2
    page1 = client.get(
        f"/v1/projects/{project_id}/engine/runs",
        headers=headers,
        params={"status": "SUCCEEDED", "limit": 2},
    ).json()
    assert [r["run_id"] for r in page1["runs"]] == ["6" * 32, "4" * 32]
    assert page1["next_cursor"] == "4" * 32

    page2 = client.get(
        f"/v1/projects/{project_id}/engine/runs",
        headers=headers,
        params={"status": "SUCCEEDED", "limit": 2, "cursor": page1["next_cursor"]},
    ).json()
    assert [r["run_id"] for r in page2["runs"]] == ["1" * 32]
    assert page2["next_cursor"] is None

    # Combined status + q text search
    combo = client.get(
        f"/v1/projects/{project_id}/engine/runs",
        headers=headers,
        params={"status": "succeeded", "q": "EXTRACT"},
    ).json()
    assert [r["run_id"] for r in combo["runs"]] == ["6" * 32, "1" * 32]
    assert combo["next_cursor"] is None

    # Filter AUDIT_FAILED and INVALID_RECEIPT
    audit = client.get(
        f"/v1/projects/{project_id}/engine/runs",
        headers=headers,
        params={"status": "AUDIT_FAILED"},
    ).json()
    assert [r["run_id"] for r in audit["runs"]] == ["3" * 32]

    invalid = client.get(
        f"/v1/projects/{project_id}/engine/runs",
        headers=headers,
        params={"status": "INVALID_RECEIPT"},
    ).json()
    assert [r["run_id"] for r in invalid["runs"]] == ["5" * 32]


def test_list_engine_runs_caps_receipt_scanning_and_returns_continuation_cursor(
    client, headers, project_id, monkeypatch
):
    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    # 5 runs: oldest is SUCCEEDED, 4 newer runs are FAILED.
    specs = [
        ("1" * 32, "SUCCEEDED", "run", "run", base),
        ("2" * 32, "FAILED", "run", "run", base + timedelta(minutes=1)),
        ("3" * 32, "FAILED", "run", "run", base + timedelta(minutes=2)),
        ("4" * 32, "FAILED", "run", "run", base + timedelta(minutes=3)),
        ("5" * 32, "FAILED", "run", "run", base + timedelta(minutes=4)),
    ]
    fake_queue = _seed_runs(project_id, specs)
    monkeypatch.setattr(engine_router, "queue", lambda: fake_queue)
    monkeypatch.setattr(engine_router, "MAX_RUN_SCAN", 2)

    # First request scans at most 2 receipts ("5"*32, "4"*32) and returns a continuation cursor.
    p1 = client.get(
        f"/v1/projects/{project_id}/engine/runs",
        headers=headers,
        params={"status": "SUCCEEDED", "limit": 5},
    ).json()
    assert p1["runs"] == []
    assert p1["next_cursor"] == "4" * 32
    assert len(fake_queue.calls) == 2

    # Second request scans next 2 receipts ("3"*32, "2"*32) and continues.
    p2 = client.get(
        f"/v1/projects/{project_id}/engine/runs",
        headers=headers,
        params={"status": "SUCCEEDED", "limit": 5, "cursor": p1["next_cursor"]},
    ).json()
    assert p2["runs"] == []
    assert p2["next_cursor"] == "2" * 32
    assert len(fake_queue.calls) == 4

    # Third request scans the remaining receipt ("1"*32) and finds the match.
    p3 = client.get(
        f"/v1/projects/{project_id}/engine/runs",
        headers=headers,
        params={"status": "SUCCEEDED", "limit": 5, "cursor": p2["next_cursor"]},
    ).json()
    assert [r["run_id"] for r in p3["runs"]] == ["1" * 32]
    assert p3["next_cursor"] is None
    assert len(fake_queue.calls) == 5


def test_list_engine_runs_matches_stop_requested_and_stopped_flags(client, headers, project_id, monkeypatch):
    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    running_stop = "a" * 32
    paused_stop = "b" * 32
    plain_running = "c" * 32
    fake_queue = _seed_runs(
        project_id,
        [
            (plain_running, "RUNNING", "run", "run", base),
            (paused_stop, "PAUSED", "run", "run", base + timedelta(minutes=1)),
            (running_stop, "RUNNING", "run", "run", base + timedelta(minutes=2)),
        ],
    )
    fake_queue._statuses[running_stop]["stop_requested"] = True
    fake_queue._statuses[paused_stop]["stop_requested"] = True
    monkeypatch.setattr(engine_router, "queue", lambda: fake_queue)

    req = client.get(
        f"/v1/projects/{project_id}/engine/runs",
        headers=headers,
        params={"status": "STOP_REQUESTED"},
    )
    assert req.status_code == 200, req.text
    assert [r["run_id"] for r in req.json()["runs"]] == [running_stop]

    stopped = client.get(
        f"/v1/projects/{project_id}/engine/runs",
        headers=headers,
        params={"status": "STOPPED"},
    )
    assert stopped.status_code == 200, stopped.text
    assert [r["run_id"] for r in stopped.json()["runs"]] == [paused_stop]


def test_list_engine_runs_bounds_orphaned_audit_event_scan(client, headers, project_id, monkeypatch):
    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    with SessionLocal() as session:
        for idx in range(10):
            session.add(
                AuditEvent(
                    project_id=project_id,
                    actor="dev",
                    action="engine.submit",
                    object_type="engine_run",
                    object_id=f"{idx:032x}",
                    detail={},
                    correlation_id=f"orphan-{idx}",
                    created_at=base + timedelta(minutes=idx),
                )
            )
        session.commit()

    monkeypatch.setattr(engine_router, "MAX_RUN_SCAN", 1)
    resp = client.get(f"/v1/projects/{project_id}/engine/runs", headers=headers, params={"limit": 5})
    assert resp.status_code == 200, resp.text
    assert resp.json() == {"runs": [], "next_cursor": None}
