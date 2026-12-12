"""The mesh stage projects tile progress, ETA and the frozen request."""

from __future__ import annotations

from studio_api.db import SessionLocal
from studio_api.models import Run
from test_mesh_extraction import complete_mesh, mesh_assignment


def monitoring(client, headers, project_id, run_id):
    response = client.get(f"/v1/projects/{project_id}/runs/{run_id}/monitoring", headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


def test_completed_mesh_reports_finished_tiles_requested_levels_and_result(client, headers, project_id, worker):
    from studio_adapters.mesh_extract import run_mesh

    run, assignment = mesh_assignment(client, headers, project_id, worker)
    with SessionLocal() as session:
        config = session.get(Run, run["id"]).frozen_request["config"]
    run_mesh(config, assignment["output_path"])
    assert complete_mesh(client, worker, assignment, 0)["run_state"] == "COMPLETED"

    stage = next(
        stage for stage in monitoring(client, headers, project_id, run["id"])["stages"] if stage.get("mesh_monitor")
    )
    mesh = stage["mesh_monitor"]
    assert stage["label"] == "Mesh extraction"
    assert stage["state"] == "complete"
    assert mesh["finished"] is True and mesh["phase"] == "Finished"
    assert mesh["completed"] == mesh["total"]
    assert mesh["requested"] == [{"phi": 2.5, "w": 2.5}]
    assert len(mesh["levels"]) == 1
    assert mesh["levels"][0]["empty"] is (mesh["levels"][0]["faces"] == 0)
    assert stage["counters"]["tiles_completed"] == stage["counters"]["tiles_total"]


def test_running_mesh_reports_the_tile_cursor_without_per_mesh_claims(client, headers, project_id, worker):
    import json
    from pathlib import Path

    run, assignment = mesh_assignment(client, headers, project_id, worker)
    output = Path(assignment["output_path"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "STATUS.json").write_text(json.dumps({"status": "EXTRACTING", "next_tile": 3, "total_tiles": 32}))
    stage = next(
        stage for stage in monitoring(client, headers, project_id, run["id"])["stages"] if stage.get("mesh_monitor")
    )
    mesh = stage["mesh_monitor"]
    assert (mesh["completed"], mesh["total"], mesh["unit"]) == (3, 32, "tiles")
    assert mesh["phase"] == "Extracting tiles"
    assert mesh["levels"] is None and mesh["eta_seconds"] is None
