"""Historical read-only monitoring for existing wf.prepared_mesh runs."""

from __future__ import annotations

import json
from pathlib import Path

from studio_api.db import SessionLocal
from studio_api.models import Attempt, Run
from studio_api.services.paths import run_output_path


def _historical_mesh_run(project_id: str, *, state: str = "RUNNING") -> tuple[str, Path]:
    with SessionLocal() as session:
        run = Run(
            project_id=project_id,
            name="Historical mesh",
            operation_id="wf.prepared_mesh",
            workspace_rel=f"runs/{__import__('uuid').uuid4().hex}",
            state=state,
            execution_state=state,
            request={"parameters": {"levels": [2.5], "geometry": {"sheet_step": 1.0}}},
            frozen_request={"levels": [2.5], "geometry": {"sheet_step": 1.0}},
            created_by="dev",
        )
        session.add(run)
        session.flush()
        output = run_output_path(run.id)
        output.mkdir(parents=True, exist_ok=True)
        attempt = Attempt(
            run_id=run.id,
            attempt_no=1,
            action="start",
            state="RUNNING" if state == "RUNNING" else "EXITED",
            exit_code=None if state == "RUNNING" else 0,
            compiled={"output_path": str(output)},
        )
        session.add(attempt)
        session.commit()
        return run.id, output


def monitoring(client, headers, project_id, run_id):
    response = client.get(f"/v1/projects/{project_id}/runs/{run_id}/monitoring", headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


def test_completed_mesh_reports_finished_tiles_requested_levels_and_result(client, headers, project_id):
    run_id, output = _historical_mesh_run(project_id, state="COMPLETED")
    (output / "STATUS.json").write_text(json.dumps({"status": "MESH_READY", "next_tile": 4, "total_tiles": 4}))
    (output / "MESH.json").write_text(
        json.dumps(
            {
                "schema": "winding-mesh-v1",
                "status": "MESH_READY",
                "levels": [{"id": 0, "level": 2.5, "faces": 0, "vertices": 0, "components": 0}],
            }
        )
    )
    stage = next(
        stage for stage in monitoring(client, headers, project_id, run_id)["stages"] if stage.get("mesh_monitor")
    )
    mesh = stage["mesh_monitor"]
    assert stage["label"] == "Mesh extraction"
    assert stage["state"] == "complete"
    assert mesh["finished"] is True and mesh["phase"] == "Finished"
    assert mesh["completed"] == mesh["total"]
    assert mesh["requested"] == [{"phi": 2.5, "w": 2.5}]
    assert len(mesh["levels"]) == 1
    assert mesh["levels"][0]["empty"] is True
    assert stage["counters"]["tiles_completed"] == stage["counters"]["tiles_total"]


def test_running_mesh_reports_the_tile_cursor_without_per_mesh_claims(client, headers, project_id):
    run_id, output = _historical_mesh_run(project_id, state="RUNNING")
    (output / "STATUS.json").write_text(json.dumps({"status": "EXTRACTING", "next_tile": 3, "total_tiles": 32}))
    stage = next(
        stage for stage in monitoring(client, headers, project_id, run_id)["stages"] if stage.get("mesh_monitor")
    )
    mesh = stage["mesh_monitor"]
    assert (mesh["completed"], mesh["total"], mesh["unit"]) == (3, 32, "tiles")
    assert mesh["phase"] == "Extracting tiles"
    assert mesh["levels"] is None and mesh["eta_seconds"] is None
