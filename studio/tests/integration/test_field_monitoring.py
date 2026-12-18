"""Field monitoring reads producer state, never changes the running calculation."""

import hashlib
import json
import sqlite3

import pytest
from test_monitoring import mark_current, monitor
from test_run_lifecycle import claim, make_run


def setup_field(client, headers, project_id, worker):
    from pathlib import Path

    run, _ = make_run(client, headers, project_id)
    assignment = claim(client, worker)
    root = Path(assignment["output_path"])
    (root / "pairs").mkdir(parents=True)
    (root / "RUN.json").write_text(
        json.dumps(
            dict(
                status="RUNNING",
                active_stage="field",
                stages={},
                config=dict(until="field", bounded_preparation=True, sweeps=4),
            )
        )
    )
    mark_current(root / "RUN.json")
    (root / "FIBRES.json").write_text(json.dumps(dict(count=4)))
    with sqlite3.connect(root / "pairs/pairs.sqlite") as db:
        db.executescript(
            "CREATE TABLE done(id INTEGER PRIMARY KEY); INSERT INTO done VALUES (1),(4);"
            "CREATE TABLE pairs(id INTEGER PRIMARY KEY); INSERT INTO pairs VALUES (7),(9);"
        )
    return run, assignment, root


def test_catalog_progress_exists_before_solver_checkpoint_and_is_read_only(client, headers, project_id, worker):
    run, _, root = setup_field(client, headers, project_id, worker)
    path = root / "pairs/pairs.sqlite"
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    stage = next(s for s in monitor(client, headers, project_id, run["id"])["stages"] if s["id"] == "field")
    field = stage["field_monitor"]
    assert field["phase"] == "catalog"
    assert field["phases"][0] == dict(
        id="catalog", label="Pair catalog", state="running", completed=2, total=4, unit="curves"
    )
    assert field["last_pair_id"] == 9  # Not a fabricated row count for noncontiguous IDs.
    assert field["latest_solver"] == {} and field["verification"]["global_converged"] is None
    assert stage["phase"] == "Pair catalog"
    assert field["eta_seconds"] is None and field["last_progress_at"] is None
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO done VALUES (5)")
    updated = next(s for s in monitor(client, headers, project_id, run["id"])["stages"] if s["id"] == "field")
    assert updated["field_monitor"]["last_progress_at"] is not None


def checkpoint(root, progress, chunks=2):
    (root / "pairs/PAIRS.json").write_text(json.dumps(dict(sha256="a" * 64)))
    (root / "field").mkdir(exist_ok=True)
    (root / "field/CHECKPOINT.json").write_text(
        json.dumps(dict(shape=[8, 8, 8], chunk=4, chunks={str(i): {} for i in range(chunks)}, progress=progress))
    )


def test_initialization_and_sweeps_are_separate_from_global_convergence(client, headers, project_id, worker):
    run, _, root = setup_field(client, headers, project_id, worker)
    checkpoint(root, {"initialization_done": False})

    def field():
        return next(s for s in monitor(client, headers, project_id, run["id"])["stages"] if s["id"] == "field")[
            "field_monitor"
        ]

    value = field()
    assert value["phase"] == "initialization"
    assert value["phases"][1]["completed"] == 2 and value["phases"][1]["total"] == 8
    checkpoint(
        root,
        dict(
            initialization_done=True,
            sweep=2,
            next_block=3,
            completed_sweeps=[{"sweep": 1}],
            solver=dict(iterations=209, relative_residual=9e-7, converged=True),
        ),
        chunks=8,
    )
    value = field()
    assert value["phase"] == "solve"
    assert value["phases"][2]["completed"] == 11 and value["phases"][2]["total"] == 32
    assert value["latest_solver"]["iterations"] == 209
    assert value["verification"]["global_converged"] is None
    (root / "field/STATUS.json").write_text(json.dumps(dict(status="SWEEP_BUDGET_REACHED")))
    value = field()
    assert value["phase"] == "verification" and value["phases"][3]["total"] is None
    (root / "GLOBAL_RESIDUAL.json").write_text(
        json.dumps(dict(status="COMPLETE", global_converged=False, residual_l2=2.0, rhs_l2=1.0))
    )
    value = field()
    assert value["verification"]["global_converged"] is False
    assert value["verification"]["residual_l2"] == 2.0


@pytest.mark.parametrize("bad", ["busy", "view", "symlink", "malformed"])
def test_bad_catalog_is_unavailable_not_zero_or_a_monitor_failure(client, headers, project_id, worker, bad):
    run, _, root = setup_field(client, headers, project_id, worker)
    path = root / "pairs/pairs.sqlite"
    writer = sqlite3.connect(path)
    try:
        if bad == "busy":
            writer.execute("BEGIN EXCLUSIVE")
        elif bad == "view":
            writer.executescript("DROP TABLE done; CREATE VIEW done AS SELECT 1 AS id;")
        elif bad == "symlink":
            writer.close()
            path.rename(root / "pairs/original.sqlite")
            path.symlink_to(root / "pairs/original.sqlite")
        else:
            writer.close()
            path.write_bytes(b"not sqlite")
        data = monitor(client, headers, project_id, run["id"])
        value = next(s for s in data["stages"] if s["id"] == "field")["field_monitor"]
        assert value["phases"][0]["completed"] is None
        assert data["diagnostics"]
    finally:
        writer.close()


def test_historical_attempt_never_reads_current_catalog(client, headers, project_id, worker):
    from studio_api.db import SessionLocal
    from studio_api.models import Attempt

    run, assignment, _ = setup_field(client, headers, project_id, worker)
    with SessionLocal() as session:
        old = session.get(Attempt, assignment["attempt_id"])
        session.add(Attempt(run_id=run["id"], attempt_no=2, state="RUNNING", action="resume", compiled=old.compiled))
        session.commit()
    data = monitor(client, headers, project_id, run["id"], attempt_id=assignment["attempt_id"])
    assert data["historical"]
    assert all("field_monitor" not in s for s in data["stages"])


def test_stale_global_result_is_not_current_convergence(client, headers, project_id, worker):
    import os

    run, _, root = setup_field(client, headers, project_id, worker)
    checkpoint(root, dict(initialization_done=True, sweep=1, next_block=1, solver={"iterations": 4}), chunks=8)
    path = root / "GLOBAL_RESIDUAL.json"
    path.write_text(json.dumps(dict(global_converged=True, residual_l2=0.0, rhs_l2=1.0)))
    os.utime(path, (100, 100))
    field = next(s for s in monitor(client, headers, project_id, run["id"])["stages"] if s["id"] == "field")[
        "field_monitor"
    ]
    assert field["verification"]["global_converged"] is None


def test_checkpoint_sweep_budget_overrides_original_configuration(client, headers, project_id, worker):
    run, _, root = setup_field(client, headers, project_id, worker)
    checkpoint(root, dict(initialization_done=True, sweep=4, next_block=8), chunks=8)
    path = root / "field/CHECKPOINT.json"
    value = json.loads(path.read_text())
    value["identity"] = {"sweeps": 8}
    path.write_text(json.dumps(value))
    field = next(s for s in monitor(client, headers, project_id, run["id"])["stages"] if s["id"] == "field")[
        "field_monitor"
    ]
    assert field["phase"] == "solve" and field["sweeps"] == 8
    assert field["phases"][2]["completed"] == 32 and field["phases"][2]["total"] == 64


def test_live_sweep_history_appends_saved_changes_without_inventing_residuals(client, headers, project_id, worker):
    run, _, root = setup_field(client, headers, project_id, worker)
    progress = dict(
        initialization_done=True,
        sweep=2,
        next_block=3,
        completed_sweeps=[dict(sweep=1, cores=8, max_core_update=12.5)],
        solver=dict(relative_residual=9e-7),
    )
    checkpoint(root, progress, chunks=8)
    path = root / "field/CHECKPOINT.json"
    before = path.read_bytes()

    def history():
        return next(s for s in monitor(client, headers, project_id, run["id"])["stages"] if s["id"] == "field")[
            "field_monitor"
        ]["sweep_history"]

    value = history()
    assert value["checkpoint_sha256"] == hashlib.sha256(before).hexdigest()
    assert value["sweep_budget"] == 4
    assert value["rows"] == [dict(sweep=1, cores=8, max_core_update=12.5, verification=None)]
    assert path.read_bytes() == before
    progress.update(
        sweep=3,
        next_block=0,
        completed_sweeps=[dict(sweep=1, cores=8, max_core_update=12.5), dict(sweep=2, cores=8, max_core_update=0)],
    )
    checkpoint(root, progress, chunks=8)
    value = history()
    assert value["rows"][1] == dict(sweep=2, cores=8, max_core_update=0, verification=None)
    assert value["completed_sweeps"] == 2 and value["omitted_sweeps"] == 0


@pytest.mark.parametrize(
    "rows",
    [
        [{"sweep": 1, "cores": 7}],
        [{"sweep": 2, "cores": 8}],
        [{"sweep": 1, "cores": 8}, {"sweep": 1, "cores": 8}],
        [{"sweep": True, "cores": 8}],
        ["bad"],
        {"sweep": 1},
        [{"sweep": 1, "cores": 8}, {"sweep": 2, "cores": 8}, {"sweep": 3, "cores": 8}],
    ],
)
def test_sweep_history_rejects_uncommitted_or_malformed_rows(client, headers, project_id, worker, rows):
    run, _, root = setup_field(client, headers, project_id, worker)
    checkpoint(root, dict(initialization_done=True, sweep=2, next_block=8, completed_sweeps=rows), chunks=8)
    field = next(s for s in monitor(client, headers, project_id, run["id"])["stages"] if s["id"] == "field")[
        "field_monitor"
    ]
    assert field["sweep_history"] is None


def test_sweep_history_bounds_visible_rows_and_preserves_missing_changes(client, headers, project_id, worker):
    run, _, root = setup_field(client, headers, project_id, worker)
    checkpoint(
        root,
        dict(
            initialization_done=True,
            sweep=301,
            next_block=0,
            completed_sweeps=[dict(sweep=i, cores=8, max_core_update=-1) for i in range(1, 301)],
        ),
        chunks=8,
    )
    path = root / "field/CHECKPOINT.json"
    value = json.loads(path.read_text())
    value["identity"] = {"sweeps": 400}
    path.write_text(json.dumps(value))
    field = next(s for s in monitor(client, headers, project_id, run["id"])["stages"] if s["id"] == "field")[
        "field_monitor"
    ]
    history = field["sweep_history"]
    assert history["completed_sweeps"] == 300 and history["omitted_sweeps"] == 44
    assert len(history["rows"]) == 256 and history["rows"][0]["sweep"] == 45
    assert history["rows"][-1]["max_core_update"] is None


def finished_field(client, headers, project_id, worker):
    from datetime import datetime, timedelta, timezone

    from studio_api.db import SessionLocal
    from studio_api.models import Attempt, Run

    run, assignment, root = setup_field(client, headers, project_id, worker)
    checkpoint(
        root,
        dict(
            sweep=4, next_block=8, nonconverged_solves=0, completed_sweeps=[dict(sweep=i, cores=8) for i in range(1, 5)]
        ),
        chunks=8,
    )
    path = root / "field/CHECKPOINT.json"
    value = json.loads(path.read_text())
    value["identity"] = dict(
        sweeps=4,
        dtype="float64",
        device="cuda",
        rtol=1e-6,
        maxiter=2000,
        halo=2,
        spacing_xyz=[2.0, 3.0, 4.0],
        origin_xyz=[0.0, 0.0, 10.0],
    )
    path.write_text(json.dumps(value))
    (root / "field/STATUS.json").write_text(
        json.dumps(dict(status="SWEEP_BUDGET_REACHED", stored_bytes=347097917, elapsed_s=2208.7676691779634))
    )
    (root / "GLOBAL_RESIDUAL.json").write_text(
        json.dumps(
            dict(
                status="NONCONVERGED",
                checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                global_converged=False,
                relative_residual=0.35864852490356036,
                residual_l2=761.9382288906617,
                rhs_l2=2124.470549810695,
                rtol=1e-6,
                fixed_storage_max_error=0.0,
                total_nodes=512,
                free_nodes=511,
                observed_nodes=200,
                solver_backend=dict(dtype="float64", device="cuda:0", gpu_name="Test GPU"),
            )
        )
    )
    saved = json.loads((root / "RUN.json").read_text())
    saved["status"] = "PAUSED"
    (root / "RUN.json").write_text(json.dumps(saved))
    mark_current(root / "RUN.json")
    mark_current(root / "GLOBAL_RESIDUAL.json")
    with SessionLocal() as session:
        a = session.get(Attempt, assignment["attempt_id"])
        a.state, a.exit_code = "EXITED", 0
        a.started_at = datetime.now(timezone.utc) - timedelta(seconds=20)
        a.ended_at = datetime.now(timezone.utc) + timedelta(seconds=1)
        session.get(Run, run["id"]).state = "PAUSED"
        session.commit()
    return run, assignment, root


def test_sweep_history_attaches_current_verified_result_only_to_measured_sweep(client, headers, project_id, worker):
    run, assignment, root = finished_field(client, headers, project_id, worker)
    data = monitor(client, headers, project_id, run["id"])
    history = next(s for s in data["stages"] if s["id"] == "field")["field_monitor"]["sweep_history"]
    assert all(row["verification"] is None for row in history["rows"][:3])
    measured = history["rows"][3]["verification"]
    assert measured["relative_residual"] == 0.35864852490356036 and measured["rtol"] == 1e-6
    assert measured["checkpoint_sha256"] == history["checkpoint_sha256"]
    assert measured["attempt_id"] == assignment["attempt_id"] and measured["sweep_budget"] == 4
    assert measured["observed_at"] == (root / "GLOBAL_RESIDUAL.json").stat().st_mtime


def test_sweep_history_keeps_finished_measurement_after_attempt_is_old(client, headers, project_id, worker):
    import os
    from datetime import datetime, timedelta, timezone

    from studio_api.db import SessionLocal
    from studio_api.models import Attempt

    run, assignment, root = finished_field(client, headers, project_id, worker)
    with SessionLocal() as session:
        attempt = session.get(Attempt, assignment["attempt_id"])
        attempt.created_at = datetime.now(timezone.utc) - timedelta(hours=2)
        attempt.ended_at = datetime.now(timezone.utc) - timedelta(hours=1)
        measured = attempt.ended_at.timestamp() - 10
        session.commit()
    os.utime(root / "field/CHECKPOINT.json", (measured - 10, measured - 10))
    os.utime(root / "GLOBAL_RESIDUAL.json", (measured, measured))
    data = monitor(client, headers, project_id, run["id"])
    history = next(s for s in data["stages"] if s["id"] == "field")["field_monitor"]["sweep_history"]
    assert history["rows"][3]["verification"] is not None
    assert history["rows"][3]["verification"]["observed_at"] == measured


@pytest.mark.parametrize(
    "evidence", ["bound", "wrong_sha", "broken_chain", "legacy", "invalid_norm", "stopped", "other_output"]
)
def test_sweep_history_uses_only_extension_bound_saved_reports(client, headers, project_id, worker, evidence):
    from studio_api.db import SessionLocal
    from studio_api.models import Attempt, Run

    run, assignment, root = finished_field(client, headers, project_id, worker)
    snapshot = monitor(client, headers, project_id, run["id"])
    old_field = next(s for s in snapshot["stages"] if s["id"] == "field")["field_monitor"]
    old_sha = next(s["value"] for s in old_field["result"]["specs"] if s["label"] == "Checkpoint SHA-256")
    if evidence == "wrong_sha":
        next(s for s in old_field["result"]["specs"] if s["label"] == "Checkpoint SHA-256")["value"] = "b" * 64
    elif evidence == "legacy":
        old_field.pop("result")
    elif evidence == "invalid_norm":
        next(s for s in old_field["result"]["specs"] if s["label"] == "Relative residual")["value"] = float("nan")
    with SessionLocal() as session:
        old = session.get(Attempt, assignment["attempt_id"])
        old.supervisor = {"monitoring": snapshot, **({"stop_requested": True} if evidence == "stopped" else {})}
        compiled = dict(old.compiled)
        if evidence == "other_output":
            old.compiled = {**compiled, "output_path": str(root / "different")}
        new = Attempt(run_id=run["id"], attempt_no=2, action="resume", state="RUNNING", compiled=compiled)
        session.add(new)
        session.get(Run, run["id"]).state = "RUNNING"
        session.commit()
    path = root / "field/CHECKPOINT.json"
    value = json.loads(path.read_text())
    value["identity"]["sweeps"] = 8
    value["progress"].update(sweep=5, next_block=1)
    value["sweep_extensions"] = [
        dict(**{"from": 4, "to": 7 if evidence == "broken_chain" else 8}, previous_checkpoint_sha256=old_sha)
    ]
    path.write_text(json.dumps(value))
    mark_current(path)
    assert path.stat().st_mtime > (root / "GLOBAL_RESIDUAL.json").stat().st_mtime
    saved = json.loads((root / "RUN.json").read_text())
    saved["status"] = "RUNNING"
    (root / "RUN.json").write_text(json.dumps(saved))
    mark_current(root / "RUN.json")
    (root / "field/STATUS.json").write_text(json.dumps(dict(status="RUNNING")))
    mark_current(root / "field/STATUS.json")
    data = monitor(client, headers, project_id, run["id"])
    field = next(s for s in data["stages"] if s["id"] == "field")["field_monitor"]
    assert field["result"] is None and field["verification"]["global_converged"] is None
    rows = field["sweep_history"]["rows"]
    assert all(row["verification"] is None for row in rows[:3])
    if evidence == "bound":
        assert rows[3]["verification"]["relative_residual"] == 0.35864852490356036
        assert rows[3]["verification"]["attempt_id"] == assignment["attempt_id"]
        historical = monitor(client, headers, project_id, run["id"], attempt_id=assignment["attempt_id"])
        old_history = next(s for s in historical["stages"] if s["id"] == "field")["field_monitor"]["sweep_history"]
        assert historical["historical"] and old_history["sweep_budget"] == 4
        assert old_history["checkpoint_sha256"] == old_sha
    else:
        assert rows[3]["verification"] is None


def test_finished_nonconverged_report_is_not_an_interruption(client, headers, project_id, worker):
    run, _, root = finished_field(client, headers, project_id, worker)
    before = {p: p.read_bytes() for p in root.rglob("*.json")}
    data = monitor(client, headers, project_id, run["id"])
    stage = next(s for s in data["stages"] if s["id"] == "field")
    result = stage["field_monitor"].get("result")
    assert result is not None
    assert result["execution_finished"] and result["global_converged"] is False and result["ready"] is False
    assert (result["completed_sweeps"], result["sweep_budget"], result["completed_solves"]) == (4, 4, 32)
    specs = {r["label"]: r["value"] for r in result["specs"]}
    assert specs["Relative residual"] == 0.35864852490356036
    assert specs["Relative target (rtol)"] == 1e-6
    assert specs["Stored field payload (bytes)"] == 347097917
    assert specs["Grid shape (ZYX)"] == [8, 8, 8]
    assert specs["Verification time (s)"] is None
    assert stage["state"] == "complete"
    assert before == {p: p.read_bytes() for p in before}


@pytest.mark.parametrize("bad", ["stop", "failed", "hash", "stale", "incomplete", "symlink", "malformed", "oversized"])
def test_finished_report_rejects_unbound_or_unfinished_results(client, headers, project_id, worker, bad):
    import os

    from studio_api.db import SessionLocal
    from studio_api.models import Attempt, Run

    run, assignment, root = finished_field(client, headers, project_id, worker)
    path = root / "GLOBAL_RESIDUAL.json"
    if bad in ("stop", "failed"):
        with SessionLocal() as session:
            if bad == "stop":
                session.get(Run, run["id"]).stop_requested = True
            else:
                session.get(Attempt, assignment["attempt_id"]).exit_code = 1
            session.commit()
    elif bad == "stale":
        os.utime(path, (100, 100))
    elif bad == "hash":
        value = json.loads(path.read_text())
        value["checkpoint_sha256"] = "b" * 64
        path.write_text(json.dumps(value))
    elif bad == "incomplete":
        p = root / "field/CHECKPOINT.json"
        value = json.loads(p.read_text())
        value["progress"]["next_block"] = 7
        p.write_text(json.dumps(value))
        value = json.loads(path.read_text())
        value["checkpoint_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        path.write_text(json.dumps(value))
    elif bad == "symlink":
        path.rename(root / "original.json")
        path.symlink_to(root / "original.json")
    else:
        path.write_text("{" if bad == "malformed" else " " * (2 << 20))
    if bad in ("hash", "incomplete", "malformed", "oversized"):
        mark_current(path)
    stage = next(s for s in monitor(client, headers, project_id, run["id"])["stages"] if s["id"] == "field")
    assert stage["field_monitor"].get("result") is None
    assert stage["state"] != "complete"


def test_verified_result_uses_producer_status_and_bound_field_publication(client, headers, project_id, worker):
    run, _, root = finished_field(client, headers, project_id, worker)
    path = root / "GLOBAL_RESIDUAL.json"
    value = json.loads(path.read_text())
    value.update(status="VERIFIED", global_converged=True, relative_residual=1e-7, residual_l2=0.0002)
    path.write_text(json.dumps(value))
    mark_current(path)
    (root / "FIELD.json").write_text(
        json.dumps(dict(status="FIELD_READY", global_converged=True, checkpoint_sha256=value["checkpoint_sha256"]))
    )
    stage = next(s for s in monitor(client, headers, project_id, run["id"])["stages"] if s["id"] == "field")
    result = stage["field_monitor"]["result"]
    assert result is not None and result["global_converged"] and result["ready"]


@pytest.mark.parametrize("bad", ["relative", "absolute", "fixed", "missing_fixed"])
def test_contradictory_verification_cannot_qualify_a_field(client, headers, project_id, worker, bad):
    run, _, root = finished_field(client, headers, project_id, worker)
    path = root / "GLOBAL_RESIDUAL.json"
    value = json.loads(path.read_text())
    value.update(status="VERIFIED", global_converged=True, relative_residual=1e-7, residual_l2=0.0002)
    if bad == "relative":
        value["relative_residual"] = 0.35
    if bad == "absolute":
        value["residual_l2"] = 761.0
    if bad == "fixed":
        value["fixed_storage_max_error"] = 123.0
    if bad == "missing_fixed":
        value.pop("fixed_storage_max_error")
    path.write_text(json.dumps(value))
    mark_current(path)
    (root / "FIELD.json").write_text(
        json.dumps(dict(status="FIELD_READY", global_converged=True, checkpoint_sha256=value["checkpoint_sha256"]))
    )
    stage = next(s for s in monitor(client, headers, project_id, run["id"])["stages"] if s["id"] == "field")
    assert stage["field_monitor"]["result"] is None


def test_resume_before_claim_does_not_erase_attempt_stop_intent(client, headers, project_id, worker):
    from studio_api.db import SessionLocal
    from studio_api.models import Run

    run, _, _ = finished_field(client, headers, project_id, worker)
    with SessionLocal() as session:
        saved_run = session.get(Run, run["id"])
        saved_run.stop_requested = True
        saved_run.operation_id = "wf.run"
        saved_run.frozen_request = {**saved_run.frozen_request, "until": "field"}
        session.commit()
    url = f"/v1/projects/{project_id}/runs/{run['id']}"
    current = client.get(url, headers=headers).json()
    response = client.post(
        url + "/actions", headers=headers, json=dict(action="resume", expected_revision=current["revision"], payload={})
    )
    assert response.status_code == 202, response.text
    stage = next(s for s in monitor(client, headers, project_id, run["id"])["stages"] if s["id"] == "field")
    assert stage["field_monitor"]["result"] is None


def test_two_level_schwarz_status_reports_coarse_steps_and_sweep_residuals(client, headers, project_id, worker):
    run, _, root = setup_field(client, headers, project_id, worker)
    checkpoint(
        root,
        dict(
            initialization_done=True,
            sweep=3,
            next_block=0,
            completed_sweeps=[dict(sweep=1, cores=8), dict(sweep=2, cores=8)],
        ),
        chunks=8,
    )

    def field():
        return next(s for s in monitor(client, headers, project_id, run["id"])["stages"] if s["id"] == "field")[
            "field_monitor"
        ]

    assert field()["schwarz"] is None  # One-level block runs keep the previous monitor.
    status = dict(
        status="RUNNING",
        phase="coarse-solve",
        sweep=3,
        next_block=0,
        total_blocks=8,
        completed_sweeps=[dict(sweep=1, relative_residual=0.5, coarse_s=1.5), dict(sweep=2, relative_residual=None)],
        coarse=dict(
            factor=8,
            size=4096,
            method="direct",
            setup_s=2.25,
            sweep=3,
            stage="solve",
            next_block=8,
            residual_norm=1e-3,
            relative_residual=0.01,
            solve_s=0.5,
        ),
    )
    (root / "field/STATUS.json").write_text(json.dumps(status))
    value = field()["schwarz"]
    assert value["coarse_factor"] == 8 and value["step"] == "coarse-solve"
    assert value["coarse"] == dict(
        size=4096,
        setup_s=2.25,
        residual_norm=1e-3,
        relative_residual=0.01,
        solve_s=0.5,
        sweep=3,
        next_block=8,
        method="direct",
        stage="coarse-solve",
    )
    assert value["residual_history"] == [
        dict(sweep=1, relative_residual=0.5, coarse_s=1.5),
        dict(sweep=2, relative_residual=None, coarse_s=None),
    ]
    status.update(phase="sweep")
    (root / "field/STATUS.json").write_text(json.dumps(status))
    assert field()["schwarz"]["step"] == "tiles"
    status["coarse"]["factor"] = float("nan")
    (root / "field/STATUS.json").write_text(json.dumps(status).replace("NaN", '"NaN"'))
    assert field()["schwarz"] is None  # Malformed factors never invent a coarse level.


@pytest.mark.parametrize("name", ["midrun", "final"])
def test_real_core_schwarz_status_files_are_read(client, headers, project_id, worker, name):
    """STATUS.json captured from the core coarse path (winding-field#21), copied verbatim."""
    from pathlib import Path

    run, _, root = setup_field(client, headers, project_id, worker)
    checkpoint(root, dict(initialization_done=True, sweep=1, next_block=1, completed_sweeps=[]), chunks=8)
    sample = Path(__file__).parent / "fixtures" / f"schwarz-status-{name}.json"
    (root / "field/STATUS.json").write_text(sample.read_text())
    value = next(s for s in monitor(client, headers, project_id, run["id"])["stages"] if s["id"] == "field")[
        "field_monitor"
    ]
    schwarz = value["schwarz"]
    assert schwarz["coarse_factor"] == 4
    assert (
        schwarz["coarse"]["stage"] == "done" and schwarz["coarse"]["size"] == 150 and schwarz["coarse"]["nnz"] == 3028
    )
    assert schwarz["coarse"]["method"] == "direct" and "correction_sha256" not in schwarz["coarse"]
    # No `phase` key: the finished coarse step of the current sweep means the tiles are next.
    assert schwarz["step"] == "tiles"
    if name == "midrun":
        assert schwarz["residual_history"] == []
    else:
        assert [row["sweep"] for row in schwarz["residual_history"]] == [1, 2, 3]
        assert schwarz["residual_history"][2] == dict(
            sweep=3, relative_residual=0.025145706975036698, coarse_s=0.14452752700000815
        )


def test_resumed_coarse_apply_without_setup_keys_is_still_two_level(client, headers, project_id, worker):
    run, _, root = setup_field(client, headers, project_id, worker)
    checkpoint(
        root, dict(initialization_done=True, sweep=2, next_block=0, completed_sweeps=[dict(sweep=1, cores=8)]), chunks=8
    )
    (root / "field/STATUS.json").write_text(
        json.dumps(
            dict(
                status="RUNNING",
                sweep=2,
                next_block=0,
                total_blocks=8,
                coarse=dict(factor=8, sweep=2, stage="apply", next_block=3),
            )
        )
    )
    schwarz = next(s for s in monitor(client, headers, project_id, run["id"])["stages"] if s["id"] == "field")[
        "field_monitor"
    ]["schwarz"]
    # The correction is added as each tile is read: `apply` is the tile pass of the sweep.
    assert schwarz["step"] == "tiles" and schwarz["coarse"] == dict(sweep=2, next_block=3, stage="coarse-apply")


def test_memory_tier_and_checkpoint_policy_are_reported(client, headers, project_id, worker):
    run, _, root = setup_field(client, headers, project_id, worker)
    checkpoint(root, dict(initialization_done=True, sweep=1, next_block=2, completed_sweeps=[]), chunks=8)

    def field():
        return next(s for s in monitor(client, headers, project_id, run["id"])["stages"] if s["id"] == "field")[
            "field_monitor"
        ]

    status = dict(
        status="RUNNING",
        sweep=1,
        next_block=2,
        total_blocks=8,
        checkpoint_policy=dict(
            policy="block", pending_chunks=0, flushes=2, chunks=2, bytes=4096, seconds=0.5, last_s=None, running=False
        ),
    )
    (root / "field/STATUS.json").write_text(json.dumps(status))
    value = field()
    assert value["memory"] is None  # Only present when the CLI chose a tier.
    assert value["checkpoint_policy"] == dict(
        policy="block", running=False, pending_chunks=0, flushes=2, chunks=2, bytes=4096, seconds=0.5, last_s=None
    )
    status["memory"] = dict(
        tier="disk",
        requested="auto",
        available_bytes=None,
        source="unknown",
        reserve_bytes=1 << 30,
        usable_bytes=0,
        field_bytes=1 << 40,
        observation_bytes=1 << 39,
        field_cache_bytes=0,
        observation_cache_bytes=0,
        checkpoint="sweep",
        observations_cached_fraction=0.25,
        warning="Not enough RAM for the field; using disk.",
    )
    status["checkpoint_policy"].update(policy="sweep", pending_chunks=5, running=True)
    (root / "field/STATUS.json").write_text(json.dumps(status))
    value = field()
    assert value["memory"]["tier"] == "disk" and value["memory"]["warning"].startswith("Not enough RAM")
    assert value["memory"]["available_bytes"] is None and value["memory"]["observations_cached_fraction"] == 0.25
    assert value["memory"]["note"] is None and value["memory"]["checkpoint"] == "sweep"
    assert value["checkpoint_policy"]["policy"] == "sweep" and value["checkpoint_policy"]["pending_chunks"] == 5
    status["memory"]["tier"] = "swap"
    status["checkpoint_policy"]["policy"] = "never"
    (root / "field/STATUS.json").write_text(json.dumps(status))
    value = field()
    assert value["memory"] is None and value["checkpoint_policy"] is None
