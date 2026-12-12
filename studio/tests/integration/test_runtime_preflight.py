"""Missing inference runtimes must be rejected before launching a scientific run."""

from studio_api.services import capabilities
from test_run_lifecycle import claim, make_plan, make_run

RECIPE = "ct.run.ct-only.qual-v2.native"
PARAMETERS = {
    "scroll": "PHerc0490A",
    "scan": "20250521151210",
    "ct_mode": "stream",
    "until": "field",
    "field_spacing_um": 302.4,
}
MISSING = "Lasagna Python runtime missing: /missing/lasagna-venv/bin/python"


def test_missing_lasagna_runtime_blocks_plans_and_direct_run_creation(client, headers, project_id, monkeypatch):
    monkeypatch.setattr(capabilities, "_lasagna_runtime_error", lambda *args: MISSING, raising=False)
    plan = make_plan(client, headers, project_id, recipe=RECIPE, parameters=PARAMETERS)
    assert plan["state"] == "INVALID", plan
    issue = next(e for e in plan["preflight"]["errors"] if e["code"] == "LASAGNA_RUNTIME_UNAVAILABLE")
    assert "Select imported Lasagna" in issue["message"]
    assert MISSING in issue["message"]
    assert plan["preview"] is None
    body = {"name": "missing-runtime", "recipe_id": RECIPE, "parameters": PARAMETERS, "input_revisions": {}}
    response = client.post(f"/v1/projects/{project_id}/runs", headers=headers, json=body)
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "PREFLIGHT_FAILED"
    response = client.post(f"/v1/projects/{project_id}/runs", headers=headers, json={**body, "plan_id": plan["id"]})
    assert response.status_code == 409, response.text
    assert client.get(f"/v1/projects/{project_id}/runs", headers=headers).json()["total"] == 0


def test_saved_ready_plan_rechecks_the_runtime_before_creating_a_run(client, headers, project_id, monkeypatch):
    monkeypatch.setattr(capabilities, "_lasagna_runtime_error", lambda *args: None, raising=False)
    plan = make_plan(client, headers, project_id, recipe=RECIPE, parameters=PARAMETERS)
    assert plan["state"] == "READY", plan
    monkeypatch.setattr(capabilities, "_lasagna_runtime_error", lambda *args: MISSING)
    response = client.post(
        f"/v1/projects/{project_id}/runs",
        headers=headers,
        json={
            "name": "stale-runtime",
            "recipe_id": RECIPE,
            "parameters": PARAMETERS,
            "input_revisions": {},
            "plan_id": plan["id"],
        },
    )
    assert response.status_code == 409, response.text
    assert response.json()["error"]["code"] == "PLAN_RUNTIME_CHANGED"
    assert client.get(f"/v1/projects/{project_id}/runs", headers=headers).json()["total"] == 0


def test_queued_run_rechecks_runtime_before_worker_dispatch(client, headers, project_id, worker, monkeypatch):
    monkeypatch.setattr(capabilities, "_lasagna_runtime_error", lambda *args: None, raising=False)
    run, _ = make_run(client, headers, project_id, recipe=RECIPE, parameters=PARAMETERS)
    monkeypatch.setattr(capabilities, "_lasagna_runtime_error", lambda *args: MISSING)
    assert claim(client, worker) is None
    detail = client.get(f"/v1/projects/{project_id}/runs/{run['id']}", headers=headers).json()
    assert detail["state"] == detail["execution_state"] == "BLOCKED"
    assert detail["attempt_count"] == 0
    events = client.get(f"/v1/projects/{project_id}/runs/{run['id']}/events", headers=headers).json()["events"]
    assert any(
        e["type"] == "run.blocked" and e["payload"]["errors"][0]["code"] == "LASAGNA_RUNTIME_UNAVAILABLE"
        for e in events
    )


def test_demo_never_probes_the_lasagna_runtime(client, headers, project_id, monkeypatch):
    def unexpected(*args):
        raise AssertionError("The offline classical demo does not require Lasagna")

    monkeypatch.setattr(capabilities, "_lasagna_runtime_error", unexpected, raising=False)
    assert make_plan(client, headers, project_id)["state"] == "READY"
