"""Monitoring is observational: it must not turn progress into scientific success."""

import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from studio_api.db import SessionLocal
from studio_api.models import Attempt, Run
from test_run_lifecycle import claim, make_run


def mark_current(path):
    # Filesystem timestamps can lag the database clock by one kernel tick.
    now = time.time_ns()
    os.utime(path, ns=(now, now))


def monitor(client, headers, project_id, run_id, **params):
    response = client.get(f"/v1/projects/{project_id}/runs/{run_id}/monitoring", headers=headers, params=params)
    assert response.status_code == 200, response.text
    return response.json()


def test_legacy_heartbeat_file_is_activity_not_proof_of_advance(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    assignment = claim(client, worker)
    output = Path(assignment["output_path"])
    (output / "field").mkdir(parents=True)
    (output / "RUN.json").write_text(json.dumps(dict(status="RUNNING", active_stage="field", stages={})))
    (output / "field/STATUS.json").write_text(json.dumps(dict(status="RUNNING", iterations=10)))
    result = monitor(client, headers, project_id, run["id"])
    assert result["last_progress_at"] is None and result["last_activity_at"] is not None


def test_standalone_legacy_mesh_status_is_not_generic_pending(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    assignment = claim(client, worker)
    with SessionLocal() as session:
        session.get(Run, run["id"]).operation_id = "wf.prepared_mesh"
        session.get(Attempt, assignment["attempt_id"]).state = "RUNNING"
        session.commit()
    output = Path(assignment["output_path"])
    output.mkdir(parents=True)
    (output / "STATUS.json").write_text(json.dumps(dict(status="EXTRACTING", next_tile=3, total_tiles=10)))
    result = monitor(client, headers, project_id, run["id"])
    stage = result["stages"][0]
    assert stage["state"] == "running"
    assert stage["counters"]["next_tile"] == 3 and stage["counters"]["total_tiles"] == 10


def test_current_phase_does_not_relabel_retained_field_checkpoint(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    assignment = claim(client, worker)
    output = Path(assignment["output_path"])
    (output / "field").mkdir(parents=True)
    path = output / "field/CHECKPOINT.json"
    path.write_text(json.dumps(dict(shape=[8, 8, 8], chunk=4, progress={"next_block": 7})))
    os.utime(path, (100, 100))
    now = datetime.now(timezone.utc).timestamp()
    p = Path(assignment["workspace"]) / "progress" / f"{assignment['attempt_id']}.json"
    p.parent.mkdir(parents=True)
    p.write_text(
        json.dumps(
            dict(
                schema="runtime-progress-v1",
                attempt_id=assignment["attempt_id"],
                pid=42,
                status="running",
                stage="field",
                phase="Validating prepared field inputs",
                unit=None,
                completed=0,
                total=None,
                phase_started_at=now,
                activity_at=now,
                advanced_at=None,
                counters={},
            )
        )
    )
    stage = next(s for s in monitor(client, headers, project_id, run["id"])["stages"] if s["id"] == "field")
    assert stage["progress_inherited"] is True
    assert stage["counters"]["blocks_in_sweep"] == 7 and stage["progress"]["completed"] == 0


def test_attempt_sidecar_exposes_replay_without_claiming_new_work(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    assignment = claim(client, worker)
    root = Path(assignment["workspace"])
    path = root / "progress" / f"{assignment['attempt_id']}.json"
    path.parent.mkdir(parents=True)
    now = datetime.now(timezone.utc).timestamp()
    with SessionLocal() as session:
        session.get(Attempt, assignment["attempt_id"]).created_at = datetime.fromtimestamp(now - 30, timezone.utc)
        session.commit()
    payload = dict(
        schema="runtime-progress-v1",
        attempt_id=assignment["attempt_id"],
        pid=42,
        status="running",
        stage="fibres",
        phase="Checking retained blocks",
        unit="blocks",
        completed=50,
        total=100,
        phase_started_at=now - 20,
        activity_at=now,
        advanced_at=now - 10,
        rate_per_second=2,
        eta_seconds=25,
        counters={"inherited": 100, "rechecked": 50, "new": 0},
    )
    path.write_text(json.dumps(payload))
    data = monitor(client, headers, project_id, run["id"])
    stage = next(s for s in data["stages"] if s["id"] == "fibres")
    assert stage["state"] == "running" and stage["phase"] == "Checking retained blocks"
    assert stage["progress"]["completed"] == 50 and stage["progress"]["unit"] == "blocks"
    assert stage["counters"]["new"] == 0 and stage["counters"]["rechecked"] == 50
    assert data["last_progress_at"] == now - 10 and data["last_activity_at"] == now
    from test_mcp import call, rpc

    tools = rpc(client, "tools/list")["result"]["tools"]
    tool = next(
        t["name"]
        for t in tools
        if t["description"].startswith("GET /v1/projects/{project_id}/runs/{run_id}/monitoring")
    )
    via_mcp = call(client, tool, {"path": {"project_id": project_id, "run_id": run["id"]}})["structuredContent"]["body"]
    assert next(s["progress"] for s in via_mcp["stages"] if s["id"] == "fibres")["completed"] == 50
    payload["attempt_id"] = "previous-attempt"
    path.write_text(json.dumps(payload))
    data = monitor(client, headers, project_id, run["id"])
    assert all("progress" not in s for s in data["stages"])


def test_sidecar_rejects_bad_cursors_and_no_metadata_still_gets_quiet_warning(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    assignment = claim(client, worker)
    with SessionLocal() as session:
        a = session.get(Attempt, assignment["attempt_id"])
        a.started_at = datetime.now(timezone.utc) - timedelta(minutes=10)
        session.commit()
    data = monitor(client, headers, project_id, run["id"])
    assert any("progress" in w.lower() for w in data["warnings"])


def test_fibre_receipt_before_export_does_not_complete_publication(client, headers, project_id, worker):
    import sqlite3

    run, _ = make_run(client, headers, project_id)
    output = Path(claim(client, worker)["output_path"])
    (output / "fibres").mkdir(parents=True)
    (output / "RUN.json").write_text(
        json.dumps(
            dict(status="RUNNING", active_stage="fibres", stages={}, config={"fibres": "input.afv", "until": "field"})
        )
    )
    (output / "fibres/IMPORT.json").write_text(json.dumps({"input": {"block_count": 1}}))
    with sqlite3.connect(output / "fibres/fibres.sqlite") as db:
        db.executescript("CREATE TABLE done(id INTEGER);INSERT INTO done VALUES (1); CREATE TABLE curves(id INTEGER);")
    (output / "FIBRES.json").write_text(json.dumps({"status": "FIBRES_READY", "sha256": "a" * 64}))
    stage = monitor(client, headers, project_id, run["id"])["stages"][1]
    assert stage["counters"]["final_validation_complete"] == 0
    assert stage["phase"] == "Final validation & publication"


def test_original_precedence_matches_runtime_and_native_counters_survive_projection(
    client, headers, project_id, worker
):
    run, _ = make_run(client, headers, project_id)
    output = Path(claim(client, worker)["output_path"])
    output.mkdir(parents=True)
    (output / "RUN.json").write_text(
        json.dumps(
            dict(
                status="RUNNING",
                active_stage="mesh",
                stages={},
                config={"flattening_method": "original", "surface_output": "native"},
            )
        )
    )
    mark_current(output / "RUN.json")
    data = monitor(client, headers, project_id, run["id"])
    assert [s["id"] for s in data["stages"]][-2:] == ["mesh", "original"]
    assert next(s for s in data["stages"] if s["id"] == "mesh")["state"] == "running"
    (output / "RUN.json").write_text(
        json.dumps(dict(status="RUNNING", active_stage="surfaces", stages={}, config={"surface_output": "native"}))
    )
    mark_current(output / "RUN.json")
    (output / "surfaces").mkdir()
    (output / "surfaces/STATUS.json").write_text(
        json.dumps(
            dict(
                phase="mesh",
                progress={"source_faces": 100, "face_cursor": 30, "mesh_progress": {"next_tile": 4, "total_tiles": 10}},
            )
        )
    )
    stage = next(s for s in monitor(client, headers, project_id, run["id"])["stages"] if s["id"] == "surfaces")
    assert stage["counters"]["face_cursor"] == 30
    assert stage["counters"]["next_tile"] == 4 and stage["counters"]["total_tiles"] == 10


def test_imported_fibre_progress_counts_committed_blocks_not_output_pieces(client, headers, project_id, worker):
    import sqlite3

    run, _ = make_run(client, headers, project_id)
    output = Path(claim(client, worker)["output_path"])
    (output / "fibres").mkdir(parents=True)
    (output / "RUN.json").write_text(
        json.dumps(dict(status="RUNNING", active_stage="fibres", config={"fibres": "input.afv", "until": "field"}))
    )
    (output / "fibres/IMPORT.json").write_text(json.dumps({"input": {"block_count": 10, "input_count": 8}}))
    with sqlite3.connect(output / "fibres/fibres.sqlite") as db:
        db.executescript(
            "CREATE TABLE done(fid INTEGER,block INTEGER); INSERT INTO done VALUES (1,0),(1,256),(2,0); CREATE TABLE curves(id INTEGER); INSERT INTO curves VALUES (1),(2);"
        )
    stages = monitor(client, headers, project_id, run["id"])["stages"]
    fibre = next(s for s in stages if s["id"] == "fibres")
    assert fibre["counters"]["source_blocks_completed"] == 3
    assert fibre["counters"]["source_blocks_total"] == 10
    assert fibre["counters"]["retained_pieces"] == 2
    assert fibre["counters"]["final_validation_complete"] == 0
    assert fibre["phase"] == "Checking AFV support"
    with sqlite3.connect(output / "fibres/fibres.sqlite") as db:
        db.executemany("INSERT INTO done VALUES (?,0)", [(i,) for i in range(3, 10)])
    fibre = next(s for s in monitor(client, headers, project_id, run["id"])["stages"] if s["id"] == "fibres")
    assert fibre["phase"] == "Final validation & publication"
    assert fibre["counters"]["final_validation_complete"] == 0


def test_exact_calibration_progress_is_not_sampled_or_published(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    output = Path(claim(client, worker)["output_path"])
    (output / "coarse").mkdir(parents=True)
    (output / "RUN.json").write_text(
        json.dumps(dict(status="RUNNING", active_stage="prepare", config={"until": "field"}))
    )
    (output / "coarse/IDENTITY.json").write_text(
        json.dumps(
            dict(
                native_shape=[4249, 9363, 9363],
                chunk=64,
                grid={"shape_zyx": [214, 470, 470]},
                sampling={"algorithm": "pooled-cell-moments-v1"},
            )
        )
    )
    (output / "coarse/calibration-progress.json").write_text(json.dumps(dict(next_batch=7, total_batches=24642)))
    stage = monitor(client, headers, project_id, run["id"])["stages"][0]
    assert stage["phase"] == "Exact calibration"
    assert stage["counters"]["calibration_cycles_completed"] == 7
    assert stage["counters"]["preparation_cycles_max"] == 24898
    assert stage["counters"]["calibration_complete"] == 0


def test_preparation_cycles_survive_batch_changes(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    output = Path(claim(client, worker)["output_path"])
    (output / "coarse").mkdir(parents=True)
    (output / "RUN.json").write_text(
        json.dumps(dict(status="RUNNING", active_stage="prepare", config={"until": "field"}))
    )
    identity = dict(
        native_shape=[4249, 9363, 9363],
        chunk=64,
        grid={"shape_zyx": [214, 470, 470]},
        sampling=dict(algorithm="stratified-cartesian-calibration-v1", axis_budgets=[16, 32, 64], replicates=2),
    )
    (output / "coarse/IDENTITY.json").write_text(json.dumps(identity))
    checkpoint = output / "coarse/calibration-progress.json"
    checkpoint.write_text(json.dumps(dict(budget_index=0, repeat=1, next_z=0, samples=4096)))
    stage = monitor(client, headers, project_id, run["id"])["stages"][0]
    assert stage["counters"]["calibration_cycles_completed"] == 2
    assert stage["counters"]["calibration_cycles_min"] == 12
    assert stage["counters"]["calibration_cycles_max"] == 28
    assert stage["counters"]["calibration_replicate"] == 2
    assert stage["counters"]["coarse_tiles_total"] == 256
    assert stage["counters"]["preparation_cycles_completed"] == 2
    assert stage["counters"]["preparation_cycles_min"] == 268
    assert stage["counters"]["preparation_cycles_max"] == 284
    checkpoint.write_text(json.dumps(dict(budget_index=1, repeat=0, next_z=8, samples=16384)))
    stage = monitor(client, headers, project_id, run["id"])["stages"][0]
    assert stage["counters"]["calibration_cycles_completed"] == 5
    assert stage["counters"]["calibration_batch"] == 2
    assert stage["counters"]["calibration_axis_budget"] == 32
    (output / "coarse/CALIBRATION.json").write_text(json.dumps({"approximate": True}))
    stage = monitor(client, headers, project_id, run["id"])["stages"][0]
    assert stage["phase"] == "Coarse maps"
    assert stage["counters"]["calibration_complete"] == 1
    assert stage["counters"]["preparation_cycles_completed"] == 5
    assert stage["counters"]["preparation_cycles_max"] == 261
    import sqlite3

    (output / "coarse/maps").mkdir()
    with sqlite3.connect(output / "coarse/maps/tiles.sqlite") as db:
        db.execute("CREATE TABLE tiles (key TEXT PRIMARY KEY)")
        db.execute("INSERT INTO tiles VALUES ('0_0_0')")
    stage = monitor(client, headers, project_id, run["id"])["stages"][0]
    assert stage["counters"]["preparation_cycles_completed"] == 6


def test_actual_stages_counters_reuse_and_read_only(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    assignment = claim(client, worker)
    output = Path(assignment["output_path"])
    output.mkdir(parents=True)
    (output / "RUN.json").write_text(
        json.dumps(
            dict(
                status="RUNNING",
                active_stage="field",
                updated=1000,
                config=dict(lasagna_input="/imported/manifest", fibres="/imported/fibres.afv", until="field"),
                plan=dict(stages=["prepare", "fibres", "field", "surfaces"]),
                stages=dict(prepare=dict(seconds=2.5), fibres=dict(seconds=4)),
            )
        )
    )
    (output / "field").mkdir()
    (output / "field/CHECKPOINT.json").write_text(
        json.dumps(
            dict(
                shape=[8, 8, 8],
                chunk=4,
                progress=dict(sweep=1, next_block=3, completed_sweeps=[{}]),
            )
        )
    )
    before = client.get(f"/v1/projects/{project_id}/runs/{run['id']}", headers=headers).json()
    result = monitor(client, headers, project_id, run["id"])
    assert [s["id"] for s in result["stages"]] == ["prepare", "fibres", "field"]
    assert result["stages"][0]["seconds"] == 2.5
    assert result["inputs"]["lasagna"] == "imported"
    assert result["inputs"]["fibres"] == "imported"
    assert result["stages"][1]["mode"] == "imported"
    field = result["stages"][2]
    assert field["state"] == "running"
    assert field["counters"]["blocks_in_sweep"] == 3
    assert field["counters"]["blocks_per_sweep"] == 8
    assert field["checkpoint"]["verified"] is False
    assert "eta_seconds" not in field
    after = client.get(f"/v1/projects/{project_id}/runs/{run['id']}", headers=headers).json()
    assert before == after


def test_nonconverged_field_reports_count_and_failed_block(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    assignment = claim(client, worker)
    output = Path(assignment["output_path"])
    (output / "field").mkdir(parents=True)
    (output / "RUN.json").write_text(json.dumps(dict(status="FAILED", active_stage="field", config={"until": "field"})))
    (output / "field/CHECKPOINT.json").write_text(
        json.dumps(dict(shape=[8] * 3, chunk=4, progress=dict(sweep=1, next_block=2, nonconverged_solves=1)))
    )
    (output / "field/STATUS.json").write_text(
        json.dumps(
            dict(
                status="FAILED",
                nonconvergence_policy="fail",
                failed_solve=dict(
                    sweep=1, block=2, solver=dict(reason="maxiter", iterations=50, relative_residual=0.1)
                ),
            )
        )
    )
    stage = monitor(client, headers, project_id, run["id"])["stages"][-1]
    assert stage["state"] == "interrupted"
    assert stage["counters"]["nonconverged_solves"] == 1
    assert stage["counters"]["failed_block"] == 2
    assert stage["counters"]["failed_relative_residual"] == 0.1
    assert "maxiter" in stage["detail"]


def test_partial_and_hostile_metadata_are_not_success(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    assignment = claim(client, worker)
    output = Path(assignment["output_path"])
    output.mkdir(parents=True)
    (output / "RUN.json").write_text('{"active_stage":')
    result = monitor(client, headers, project_id, run["id"])
    assert result["diagnostics"]
    assert all(s["state"] != "complete" for s in result["stages"])
    (output / "RUN.json").unlink()
    os.mkfifo(output / "RUN.json")
    result = monitor(client, headers, project_id, run["id"])
    assert result["diagnostics"]
    (output / "RUN.json").unlink()
    (output / "RUN.json").write_text(" " * ((1 << 20) + 1))
    assert monitor(client, headers, project_id, run["id"])["diagnostics"]
    (output / "RUN.json").unlink()
    outside = output.parent / "secret.json"
    outside.write_text('{"error":"DO NOT EXPOSE"}')
    (output / "RUN.json").symlink_to(outside)
    result = monitor(client, headers, project_id, run["id"])
    assert "DO NOT EXPOSE" not in json.dumps(result)


def test_reused_stages_are_not_reported_as_a_new_import(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    assignment = claim(client, worker)
    output = Path(assignment["output_path"])
    output.mkdir(parents=True)
    (output / "RUN.json").write_text(
        json.dumps(
            dict(
                status="RUNNING",
                active_stage="field",
                config={"until": "field", "fibres": "/imported.afv"},
                stages={stage: {"mode": "reused", "seconds": 0} for stage in ("prepare", "fibres")},
                reuse={"seconds": 4.5, "stages": {"fibres": {"seconds": 6894.2265}}},
            )
        )
    )
    result = monitor(client, headers, project_id, run["id"])
    for stage in result["stages"][:2]:
        assert stage["mode"] == "reused"
        assert stage["progress_inherited"] is True
        assert stage["seconds"] == 0
        assert "reused" in stage["detail"].lower()
    assert result["stages"][2]["mode"] == "calculated"


def test_attempt_scope_timing_and_stale_heartbeat(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    assignment = claim(client, worker)
    now = datetime.now(timezone.utc)
    with SessionLocal() as db:
        attempt = db.get(Attempt, assignment["attempt_id"])
        attempt.started_at = now - timedelta(seconds=120)
        attempt.heartbeat_at = now - timedelta(seconds=90)
        attempt.state = "RUNNING"
        db.get(Run, run["id"]).state = "RUNNING"
        db.commit()
    result = monitor(client, headers, project_id, run["id"])
    assert result["heartbeat"]["stale"] is True
    assert result["timing"]["attempt_seconds"] >= 120
    other, _ = make_run(client, headers, project_id, name="other")
    response = client.get(
        f"/v1/projects/{project_id}/runs/{other['id']}/monitoring",
        headers=headers,
        params={"attempt_id": assignment["attempt_id"]},
    )
    assert response.status_code == 404
    response = client.get(f"/v1/projects/not-this-project/runs/{run['id']}/monitoring", headers=headers)
    assert response.status_code == 404


def test_terminal_and_previous_attempt_do_not_show_running_stage(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    assignment = claim(client, worker)
    output = Path(assignment["output_path"])
    output.mkdir(parents=True)
    (output / "RUN.json").write_text(json.dumps(dict(active_stage="field", stages={}, plan={"stages": ["field"]})))
    mark_current(output / "RUN.json")
    with SessionLocal() as db:
        attempt = db.get(Attempt, assignment["attempt_id"])
        attempt.state = "EXITED"
        attempt.ended_at = datetime.now(timezone.utc)
        db.get(Run, run["id"]).state = "FAILED"
        db.commit()
    assert monitor(client, headers, project_id, run["id"])["stages"][0]["state"] == "interrupted"


def test_heartbeat_telemetry_and_attempt_log_tail(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    assignment = claim(client, worker)
    response = client.post(
        f"/v1/workers/attempts/{assignment['attempt_id']}/heartbeat",
        headers={"X-Worker-Token": worker["X-Worker-Token"]},
        json={
            "process_identity": {"pid": 123},
            "telemetry": {
                "sampled_at": 100,
                "rss_bytes": 4096,
                "cpu_percent": -1,
                "scope": "process-group",
                "secret": "must-not-return",
            },
        },
    )
    assert response.status_code == 200
    result = monitor(client, headers, project_id, run["id"])
    assert result["resources"]["rss_bytes"] == 4096
    assert "secret" not in result["resources"] and "cpu_percent" not in result["resources"]
    assert result["timing"]["started_at"] is not None
    logs = Path(assignment["logs_path"])
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "stdout.log").write_text("old\n" * 100 + "LATEST OUTPUT")
    (logs / "stderr.log").write_text("WARNING diagnostic")
    response = client.get(
        f"/v1/projects/{project_id}/runs/{run['id']}/logs",
        headers=headers,
        params={"attempt_id": assignment["attempt_id"], "tail": True, "limit": 20},
    )
    assert response.status_code == 200
    assert response.json()["data"].endswith("LATEST OUTPUT")
    assert response.json()["offset"] > 0
    combined = client.get(
        f"/v1/projects/{project_id}/runs/{run['id']}/logs", headers=headers, params={"stream": "both", "tail": True}
    )
    assert combined.status_code == 200
    assert "LATEST OUTPUT" in combined.json()["data"] and "WARNING diagnostic" in combined.json()["data"]
    assert combined.json()["ordering"] == "grouped-by-stream"


def test_old_attempt_cannot_inherit_latest_resume_metadata(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    assignment = claim(client, worker)
    output = Path(assignment["output_path"])
    output.mkdir(parents=True)
    (output / "RUN.json").write_text(json.dumps(dict(active_stage="field", stages={}, plan={"stages": ["field"]})))
    with SessionLocal() as db:
        old = db.get(Attempt, assignment["attempt_id"])
        old.state = "EXITED"
        old.ended_at = datetime.now(timezone.utc) - timedelta(hours=1)
        new = Attempt(run_id=run["id"], attempt_no=2, state="RUNNING", action="resume", compiled=old.compiled)
        db.add(new)
        db.get(Run, run["id"]).state = "RUNNING"
        db.commit()
    result = monitor(client, headers, project_id, run["id"], attempt_id=assignment["attempt_id"])
    assert all(s["state"] != "running" for s in result["stages"])
    assert result["diagnostics"]


def test_historical_snapshot_does_not_reuse_live_eta(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    assignment = claim(client, worker)
    with SessionLocal() as session:
        old = session.get(Attempt, assignment["attempt_id"])
        old.state = "EXITED"
        old.supervisor = {
            "monitoring": {"stages": [{"id": "field", "progress": {"eta_seconds": 10, "rate_per_second": 1}}]}
        }
        session.add(Attempt(run_id=run["id"], attempt_no=2, state="RUNNING", action="resume"))
        session.commit()
    result = monitor(client, headers, project_id, run["id"], attempt_id=assignment["attempt_id"])
    assert result["historical"]
    assert result["stages"][0]["progress"]["eta_seconds"] is None


def test_quiet_running_does_not_become_failed_and_numeric_metadata_is_finite(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    assignment = claim(client, worker)
    output = Path(assignment["output_path"])
    output.mkdir(parents=True)
    (output / "RUN.json").write_text(
        json.dumps(
            dict(
                active_stage="field",
                updated=float("nan"),
                stages={"prepare": {"seconds": float("inf")}},
                plan={"stages": ["prepare", "field"]},
            )
        )
    )
    result = monitor(client, headers, project_id, run["id"])
    assert result["stages"][0]["seconds"] is None
    assert result["stages"][1]["seconds"] is None
    assert all(s["state"] != "failed" for s in result["stages"])


def test_child_calculation_logs_and_local_solver_metrics_are_visible(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    assignment = claim(client, worker)
    output = Path(assignment["output_path"])
    (output / "lasagna-source").mkdir(parents=True)
    (output / "lasagna-source/inference.log").write_text("LASAGNA TILE 17/64")
    response = client.get(
        f"/v1/projects/{project_id}/runs/{run['id']}/logs", headers=headers, params={"stream": "lasagna", "tail": True}
    )
    assert response.status_code == 200
    assert "LASAGNA TILE 17/64" in response.json()["data"]
    (output / "RUN.json").write_text(json.dumps(dict(active_stage="field", stages={}, plan={"stages": ["field"]})))
    (output / "field").mkdir()
    (output / "field/CHECKPOINT.json").write_text(
        json.dumps(
            dict(
                shape=[8, 8, 8],
                chunk=4,
                progress={
                    "solver": {"iterations": 42, "relative_residual": 0.0001, "converged": True},
                    "core_max_update": 0.25,
                    "sweep_max_update": 0.5,
                },
            )
        )
    )
    result = monitor(client, headers, project_id, run["id"])
    assert result["stages"][0]["counters"]["local_solver_iterations"] == 42
    assert result["stages"][0]["counters"]["local_relative_residual"] == 0.0001
    assert "converged" not in result["stages"][0]["counters"]


def test_symlink_loop_cannot_break_optional_completion_snapshot(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    assignment = claim(client, worker)
    output = Path(assignment["output_path"])
    (output / "maps").mkdir(parents=True)
    (output / "RUN.json").write_text(json.dumps({"active_stage": "prepare", "stages": {}, "status": "FAILED"}))
    (output / "maps/TILES.json").symlink_to("TILES.json")
    assert monitor(client, headers, project_id, run["id"])["diagnostics"]
    response = client.post(
        f"/v1/workers/attempts/{assignment['attempt_id']}/complete",
        headers={"X-Worker-Token": worker["X-Worker-Token"]},
        json={"exit_code": 1},
    )
    assert response.status_code == 200, response.text


def test_resumed_attempt_waits_for_fresh_metadata_and_reads_only_new_child_output(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    output = Path(run["frozen_request"]["output"])
    (output / "surfaces").mkdir(parents=True)
    (output / "surfaces/worker.log").write_text("OLD CHILD OUTPUT\n")
    (output / "RUN.json").write_text(
        json.dumps(
            {
                "status": "PAUSED",
                "active_stage": "field",
                "updated": 100,
                "stages": {},
                "error": "OLD ERROR",
                "plan": {"stages": ["field"]},
            }
        )
    )
    os.utime(output / "RUN.json", (100, 100))
    with SessionLocal() as db:
        model = db.get(Run, run["id"])
        model.operation_id = "wf.run"
        model.frozen_request = {**model.frozen_request, "until": "field", "__resume_parameters": {"run": str(output)}}
        db.commit()
    assignment = claim(client, worker)
    assert assignment is not None
    result = monitor(client, headers, project_id, run["id"])
    assert all(s["state"] != "running" for s in result["stages"])
    assert "OLD ERROR" not in str(result["warnings"])
    with (output / "surfaces/worker.log").open("a") as f:
        f.write("NEW CHILD OUTPUT\n")
    response = client.get(
        f"/v1/projects/{project_id}/runs/{run['id']}/logs", headers=headers, params={"stream": "surfaces", "tail": True}
    )
    assert response.status_code == 200
    assert "NEW CHILD OUTPUT" in response.json()["data"]
    assert "OLD CHILD OUTPUT" not in response.json()["data"]


def test_failed_stage_timing_original_path_and_actual_surface_status(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    assignment = claim(client, worker)
    output = Path(assignment["output_path"])
    output.mkdir(parents=True)
    (output / "RUN.json").write_text(
        json.dumps(
            {
                "status": "FAILED",
                "active_stage": "original",
                "updated": 700,
                "config": {"flattening_method": "original", "surface_output": "atlas"},
                "stages": {"prepare": {}, "fibres": {}, "field": {}, "mesh": {}},
            }
        )
    )
    result = monitor(client, headers, project_id, run["id"])
    assert [s["id"] for s in result["stages"]] == ["prepare", "fibres", "field", "mesh", "original"]
    assert result["stages"][-1]["seconds"] is None
    (output / "RUN.json").write_text(
        json.dumps({"status": "RUNNING", "active_stage": "surfaces", "plan": {"stages": ["surfaces"]}})
    )
    (output / "surfaces").mkdir()
    (output / "surfaces/STATUS.json").write_text(
        json.dumps(
            {
                "active_level": 2,
                "phase": "mesh",
                "elapsed_s": 50,
                "progress": {"phase": "mesh", "iterations": 77, "mesh_progress": {"vertices": 123, "faces": 456}},
            }
        )
    )
    stage = monitor(client, headers, project_id, run["id"])["stages"][0]
    assert stage["phase"] == "mesh"
    assert stage["counters"]["active_level"] == 2
    assert stage["counters"]["iterations"] == 77
    assert stage["counters"]["vertices"] == 123


def test_retry_queue_time_does_not_include_previous_execution(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    assignment = claim(client, worker)
    now = datetime.now(timezone.utc)
    with SessionLocal() as db:
        attempt = db.get(Attempt, assignment["attempt_id"])
        attempt.attempt_no = 2
        attempt.created_at = now - timedelta(seconds=10)
        attempt.started_at = now - timedelta(seconds=5)
        db.get(Run, run["id"]).created_at = now - timedelta(hours=2)
        db.commit()
    timing = monitor(client, headers, project_id, run["id"])["timing"]
    assert timing["queue_seconds"] is None or timing["queue_seconds"] < 60
    assert timing["claim_to_start_seconds"] == 5


def test_cancelled_run_timing_freezes_and_classical_does_not_claim_lasagna(client, headers, project_id):
    run, _ = make_run(client, headers, project_id)
    now = datetime.now(timezone.utc)
    with SessionLocal() as db:
        model = db.get(Run, run["id"])
        model.state = "CANCELLED"
        model.created_at = now - timedelta(seconds=120)
        model.updated_at = now - timedelta(seconds=60)
        model.frozen_request = {**model.frozen_request, "prediction": "classical"}
        db.commit()
    result = monitor(client, headers, project_id, run["id"])
    assert result["timing"]["elapsed_seconds"] == 60
    assert result["inputs"]["lasagna"] == "not requested"
