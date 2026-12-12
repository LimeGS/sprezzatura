"""Worker liveness is refreshed by idle claim polling, not only by runs."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone


def test_idle_claim_poll_keeps_a_worker_online(client, worker):
    from studio_api.db import ensure_utc, session_scope
    from studio_api.models import Worker

    with session_scope() as session:
        record = session.get(Worker, worker["worker_id"])
        record.status = "OFFLINE"
        record.last_heartbeat = datetime.now(timezone.utc) - timedelta(hours=1)

    response = client.post("/v1/workers/claim", headers={"X-Worker-Token": worker["X-Worker-Token"]})
    assert response.status_code == 200, response.text
    assert response.json()["assignment"] is None

    with session_scope() as session:
        record = session.get(Worker, worker["worker_id"])
        assert record.status == "ONLINE"
        age = (datetime.now(timezone.utc) - ensure_utc(record.last_heartbeat)).total_seconds()
        assert age < 5
