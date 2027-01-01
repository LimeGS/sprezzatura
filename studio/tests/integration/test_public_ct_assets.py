"""Public CT scans used by runs stay visible as metadata-only remote assets."""

from __future__ import annotations

from sqlalchemy import func, select
from studio_api.db import SessionLocal
from studio_api.models import Resource, Run

NATIVE = "ct.run.ct-only.qual-v2.native"
PARAMETERS = {"scroll": "PHerc0175A", "scan": "20250521115057", "ct_mode": "stream", "until": "field"}
PUBLIC_CT = (
    "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0175A/volumes/"
    "20250521115057-8.640um-1.2m-116keV-masked.zarr"
)


def make_plan(client, headers, project_id, parameters):
    return client.post(
        f"/v1/projects/{project_id}/plans",
        headers=headers,
        json={"recipe_id": NATIVE, "parameters": parameters, "input_revisions": {}},
    )


def make_run(client, headers, project_id, name, parameters):
    plan = make_plan(client, headers, project_id, parameters)
    assert plan.status_code == 201, plan.text
    response = client.post(
        f"/v1/projects/{project_id}/runs",
        headers=headers,
        json={
            "name": name,
            "recipe_id": NATIVE,
            "parameters": parameters,
            "input_revisions": {},
            "plan_id": plan.json()["id"],
        },
    )
    assert response.status_code == 202, response.text


def catalog_ct_assets(client, headers, project_id):
    rows = client.get(f"/v1/projects/{project_id}/resources", headers=headers).json()["resources"]
    return [row for row in rows if row["kind"] == "ct"]


def test_run_registers_the_public_ct_once_per_project_scan(client, headers, project_id, monkeypatch):
    from studio_api.services import capabilities

    monkeypatch.setattr(capabilities, "_lasagna_runtime_error", lambda *args: None)
    make_run(client, headers, project_id, "first", PARAMETERS)
    make_run(client, headers, project_id, "second", PARAMETERS)

    assets = catalog_ct_assets(client, headers, project_id)
    assert len(assets) == 1
    assert assets[0]["name"] == "CT PHerc0175A 20250521115057"
    assert assets[0]["status"] == "AVAILABLE"
    assert assets[0]["source"] == {"kind": "remote", "uri": PUBLIC_CT}
    assert assets[0]["verification_scope"] == "REMOTE_UNVERIFIED"


def test_uncatalogued_scan_runs_without_adding_a_ct_asset(client, headers, project_id, monkeypatch):
    from studio_api.services import capabilities

    monkeypatch.setattr(capabilities, "_lasagna_runtime_error", lambda *args: None)
    make_run(
        client,
        headers,
        project_id,
        "not-catalogued",
        {"scroll": "PHerc9999Z", "scan": "20250101000000", "ct_mode": "stream", "until": "field"},
    )
    assert catalog_ct_assets(client, headers, project_id) == []


def test_backfill_registers_scans_from_existing_runs_without_new_runs(client, headers, project_id):
    from studio_api.services.public_ct import backfill

    revision_id = make_plan(client, headers, project_id, PARAMETERS).json()["recipe_revision_id"]
    with SessionLocal() as session:
        session.add(
            Run(
                project_id=project_id,
                name="old run",
                recipe_revision_id=revision_id,
                operation_id="wf.run",
                request={"parameters": {}},
                frozen_request=PARAMETERS,
                workspace_rel="workspaces/old",
                state="COMPLETED",
                created_by="dev",
            )
        )
        session.add(
            Run(
                project_id=project_id,
                name="other scan",
                recipe_revision_id=revision_id,
                operation_id="wf.run",
                request={"parameters": {"scroll": "PHerc0490A", "scan": "20250521151210", "ct_mode": "stream"}},
                frozen_request={},
                workspace_rel="workspaces/other",
                state="FAILED",
                created_by="dev",
            )
        )
        session.commit()
        assert backfill(session) == 2
        assert backfill(session) == 0
        assert (
            session.scalar(
                select(func.count())
                .select_from(Resource)
                .where(Resource.project_id == project_id, Resource.kind == "ct")
            )
            == 2
        )
