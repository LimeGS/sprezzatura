import hashlib
import json

import pytest
from studio_api.db import SessionLocal
from studio_api.models import Plan, Run
from test_prepared_asset_import import preparation_capacity  # noqa: F401
from test_run_lifecycle import claim


def parameters(body):
    body["parameters"].update(
        roi=[0, 8, 0, 8, 0, 8], field_spacing_um=40, bounded_gib=0.0625, cache_gib=0.25, reserve_gib=0
    )
    return body


def test_pair_prepares_in_run_and_dispatches_field_goal(client, headers, project_id, worker, request_body):
    body = parameters(request_body)
    response = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=body)
    assert response.status_code == 201, response.text
    plan = response.json()
    assert plan["state"] == "READY", plan["preflight"]
    argv = plan["preview"]["argv"]
    assert "--bounded-preparation" in argv
    assert argv[argv.index("--field-spacing-um") + 1] == "40"
    response = client.post(
        f"/v1/projects/{project_id}/runs", headers=headers, json={**body, "plan_id": plan["id"], "name": "direct pair"}
    )
    assert response.status_code == 202, response.text
    assignment = claim(client, worker)
    assert "--bounded-preparation" in assignment["argv"]
    assert assignment["argv"][assignment["argv"].index("--until") + 1] == "field"
    with SessionLocal() as db:
        run = db.get(Run, response.json()["id"])
        assert run.frozen_request["stride"] == 1
        assert run.frozen_request["bounded_preparation"] is True


@pytest.mark.parametrize("change", ["none", "roi", "spacing", "revision", "unsealed"])
def test_automatic_reuse_only_matches_validated_preparation(
    client, headers, project_id, worker, request_body, donor, change
):
    body = parameters(request_body)
    initial = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=body).json()
    assert initial["state"] == "READY", initial
    run_id, _, output = donor
    seal = json.dumps({"schema": "winding-prepared-asset-v1", "files": {}}).encode()
    (output / "PREPARED_ASSET.json").write_bytes(seal)
    receipt = json.loads((output / "RUN.json").read_bytes())
    receipt["config"]["bounded_preparation"] = True
    receipt["prepared_asset_sha256"] = hashlib.sha256(seal).hexdigest()
    (output / "RUN.json").write_text(json.dumps(receipt))
    with SessionLocal() as db:
        plan = db.get(Plan, initial["id"])
        run = db.get(Run, run_id)
        run.frozen_request = {**plan.payload["merged_parameters"], "until": "fibres", "output": str(output)}
        run.request = {**run.request, "input_revisions": dict(body["input_revisions"])}
        if change == "revision":
            run.request = {**run.request, "input_revisions": {**body["input_revisions"], "fibres": "another-revision"}}
        db.commit()
    if change == "roi":
        body["parameters"]["roi"] = [0, 4, 0, 8, 0, 8]
    if change == "spacing":
        body["parameters"]["field_spacing_um"] = 80
    if change == "unsealed":
        (output / "PREPARED_ASSET.json").unlink()
    response = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=body)
    assert response.status_code == 201, response.text
    plan = response.json()
    assert plan["state"] == "READY", plan
    argv = plan["preview"]["argv"]
    assert ("--reuse-from" in argv) == (change == "none")
    if change == "none":
        assert argv[argv.index("--reuse-from") + 1] == str(output)
        response = client.post(
            f"/v1/projects/{project_id}/runs",
            headers=headers,
            json={**body, "plan_id": plan["id"], "name": "auto reuse"},
        )
        assert response.status_code == 202, response.text
        assert "--reuse-from" in claim(client, worker)["argv"]
