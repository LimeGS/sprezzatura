from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import select
from studio_api.db import SessionLocal
from studio_api.errors import ApiError
from studio_api.models import ActionRequest, Run, StorageReservation
from studio_api.services.runs import apply_action
from studio_api.settings import settings
from studio_scheduler.main import expire_reservations


def bounded_request(request_body):
    return {
        **request_body,
        "parameters": {
            "device": "cpu",
            "bounded_preparation": True,
            "until": "fibres",
            "field_spacing_um": 40.0,
            "roi": [0, 8, 0, 8, 0, 8],
            "bounded_gib": 0.0625,
            "cache_gib": 0.25,
            "reserve_gib": 0,
        },
    }


def disk(monkeypatch, free):
    monkeypatch.setattr(
        "shutil.disk_usage", lambda _: namedtuple("Disk", "total used free")(1 << 30, (1 << 30) - free, free)
    )


def test_storage_preflight_includes_held_reservations(client, headers, project_id, request_body, monkeypatch):
    body = bounded_request(request_body)
    disk(monkeypatch, 400 << 20)
    first = client.post(f"/v1/projects/{project_id}/runs", headers=headers, json={**body, "name": "prepare"})
    assert first.status_code == 202, first.text
    second = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=body)
    assert second.status_code == 201, second.text
    assert second.json()["state"] == "INVALID"
    assert any(e["code"] == "INSUFFICIENT_STORAGE" for e in second.json()["preflight"]["errors"])


def test_storage_capacity_rechecked_after_plan(client, headers, project_id, request_body, monkeypatch):
    body = bounded_request(request_body)
    disk(monkeypatch, 400 << 20)
    plan = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=body).json()
    assert plan["state"] == "READY", plan
    disk(monkeypatch, 200 << 20)
    response = client.post(
        f"/v1/projects/{project_id}/runs", headers=headers, json={**body, "name": "prepare", "plan_id": plan["id"]}
    )
    assert response.status_code == 409, response.text
    assert response.json()["error"]["code"] == "INSUFFICIENT_STORAGE"


def test_terminal_reservation_released_and_resume_reacquires(client, headers, project_id, request_body, monkeypatch):
    disk(monkeypatch, 400 << 20)
    response = client.post(
        f"/v1/projects/{project_id}/runs", headers=headers, json={**bounded_request(request_body), "name": "prepare"}
    )
    assert response.status_code == 202, response.text
    run_id = response.json()["id"]
    with SessionLocal() as db:
        db.get(Run, run_id).state = "FAILED"
        db.commit()
    assert expire_reservations() == 1
    with SessionLocal() as db:
        run = db.get(Run, run_id)
        action = ActionRequest(action="resume")
        disk(monkeypatch, 200 << 20)
        with pytest.raises(ApiError, match="storage"):
            apply_action(db, run=run, action=action, role="operator", config=settings(), correlation_id="test")
        assert run.state == "FAILED"
        disk(monkeypatch, 400 << 20)
        apply_action(db, run=run, action=action, role="operator", config=settings(), correlation_id="test")
        db.flush()
        assert run.state == "QUEUED"
        rows = list(
            db.scalars(
                select(StorageReservation).where(
                    StorageReservation.run_id == run_id, StorageReservation.state == "HELD"
                )
            )
        )
        assert len(rows) == 1
        assert rows[0].bytes == 320 << 20


def test_concurrent_admission_does_not_double_reserve(client, headers, project_id, request_body, monkeypatch):
    disk(monkeypatch, 400 << 20)
    body = bounded_request(request_body)

    def start(i):
        return client.post(f"/v1/projects/{project_id}/runs", headers=headers, json={**body, "name": f"prepare-{i}"})

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(start, range(2)))
    assert sum(r.status_code == 202 for r in responses) == 1, [r.text for r in responses]
    assert all(r.status_code in (202, 409, 422) for r in responses), [r.text for r in responses]
    with SessionLocal() as db:
        assert sum(db.scalars(select(StorageReservation.bytes).where(StorageReservation.state == "HELD"))) == 320 << 20
