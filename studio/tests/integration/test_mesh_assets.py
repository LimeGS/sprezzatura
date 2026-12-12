"""Completed mesh extractions publish their level meshes as project Assets."""

from __future__ import annotations

import json
from pathlib import Path

from sqlalchemy import select
from studio_api.db import SessionLocal
from studio_api.models import Resource, Run
from test_mesh_extraction import complete_mesh, mesh_assignment


def mesh_assets(client, headers, project_id):
    rows = client.get(f"/v1/projects/{project_id}/resources", headers=headers).json()["resources"]
    return [row for row in rows if row["kind"] == "mesh"]


def test_completed_extraction_registers_each_level_with_its_receipt(client, headers, project_id, worker):
    from studio_adapters.mesh_extract import run_mesh

    run, assignment = mesh_assignment(client, headers, project_id, worker)
    with SessionLocal() as session:
        config = session.get(Run, run["id"]).frozen_request["config"]
    run_mesh(config, assignment["output_path"])
    assert complete_mesh(client, worker, assignment, 0)["run_state"] == "COMPLETED"

    receipt = json.loads((Path(assignment["output_path"]) / "MESH.json").read_text())
    levels = receipt["levels"]
    assets = mesh_assets(client, headers, project_id)
    assert len(assets) == len(levels) == 1
    assert assets[0]["name"] == f"{run['name']} · level-0000.obj"
    assert assets[0]["status"] == "AVAILABLE"
    assert assets[0]["verification_scope"] == "WORKSPACE_OUTPUT_UNVERIFIED"
    assert assets[0]["source"]["kind"] == "local"
    detail = client.get(
        f"/v1/projects/{project_id}/revisions/{assets[0]['latest_revision_id']}", headers=headers
    ).json()
    assert detail["scientific_metadata"]["faces"] == levels[0]["faces"]
    location = detail["locations"][0]
    assert location["path"].endswith("level-0000.obj") and location["is_managed"] is True


def test_publication_is_idempotent_and_backfill_recovers_existing_runs(client, headers, project_id, worker):
    from studio_adapters.mesh_extract import run_mesh
    from studio_api.services.mesh_extraction import backfill

    run, assignment = mesh_assignment(client, headers, project_id, worker)
    with SessionLocal() as session:
        config = session.get(Run, run["id"]).frozen_request["config"]
    run_mesh(config, assignment["output_path"])
    complete_mesh(client, worker, assignment, 0)
    assert len(mesh_assets(client, headers, project_id)) == 1

    with SessionLocal() as session:
        # Pretend the run completed before mesh assets were published, then backfill it.
        from sqlalchemy import delete
        from studio_api.models import ResourceLocation, ResourceRevision

        ids = [resource.id for resource in session.query(Resource).filter(Resource.kind == "mesh")]
        session.execute(
            delete(ResourceLocation).where(
                ResourceLocation.revision_id.in_(
                    select(ResourceRevision.id).where(ResourceRevision.resource_id.in_(ids))
                )
            )
        )
        session.execute(delete(ResourceRevision).where(ResourceRevision.resource_id.in_(ids)))
        session.execute(delete(Resource).where(Resource.id.in_(ids)))
        # Legacy mesh runs predate the __mesh_source marker; backfill must still find them.
        for legacy in session.query(Run).filter(Run.operation_id == "wf.prepared_mesh"):
            legacy.frozen_request = {
                key: value
                for key, value in (legacy.frozen_request or {}).items()
                if key not in {"__mesh_source", "output"}
            }
        session.commit()
        assert backfill(session) == 1
        assert backfill(session) == 0
        session.commit()
    assert len(mesh_assets(client, headers, project_id)) == 1


def test_mesh_without_a_ready_receipt_publishes_no_assets(client, headers, project_id, worker):
    run, assignment = mesh_assignment(client, headers, project_id, worker)
    output = Path(assignment["output_path"])
    output.mkdir(parents=True)
    (output / "STATUS.json").write_text(json.dumps({"status": "EXTRACTING"}))
    (output / "level-0000.obj").write_text("# partial\n")
    assert complete_mesh(client, worker, assignment, 2)["run_state"] == "FAILED"
    assert mesh_assets(client, headers, project_id) == []
