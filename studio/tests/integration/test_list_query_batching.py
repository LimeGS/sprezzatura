"""SQL query-count regression, pagination, and response parity tests for batched list endpoints."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

from sqlalchemy import event
from studio_api import db
from studio_api.models import (
    Artifact,
    Attempt,
    Evaluation,
    Experiment,
    ExperimentTrial,
    Membership,
    Run,
)
from studio_api.routers.deps import page_params
from studio_api.services import artifacts as artifacts_service
from studio_api.services import experiments as experiments_service
from studio_api.services import runs as runs_service


@contextmanager
def count_endpoint_queries():
    """Count SQL statements executed by the endpoint, excluding auth project/membership lookups."""
    statements: list[str] = []
    engine = db.engine()

    def before_cursor_execute(conn, cursor, statement, parameters, context, executemany):
        normalized = " ".join(statement.strip().lower().split())
        if normalized.startswith(("begin", "commit", "rollback", "savepoint", "release")):
            return
        if "from projects" in normalized or "from memberships" in normalized:
            return
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", before_cursor_execute)
    try:
        yield statements
    finally:
        event.remove(engine, "before_cursor_execute", before_cursor_execute)


def _seed_runs_and_artifacts(project_id: str, count: int, *, attempts_per_run: int = 3, prefix: str = "r") -> list[str]:
    base_time = datetime(2026, 1, 1, tzinfo=timezone.utc)
    run_ids: list[str] = []
    with db.SessionLocal() as session:
        for i in range(count):
            created = base_time + timedelta(seconds=i)
            run = Run(
                project_id=project_id,
                name=f"{prefix}-run-{i:03d}",
                operation_id="wf.run",
                request={"seed": i},
                frozen_request={"public_param": i, "__internal_secret": f"secret-{i}"},
                workspace_rel=f"workspaces/{prefix}-{i:03d}",
                state="COMPLETED" if i % 3 else "FAILED",
                execution_state="COMPLETED" if i % 3 else "FAILED",
                publication_state="PUBLISHED",
                numerical_state="MEASURED",
                physical_review="VALIDATED",
                created_by="dev",
                created_at=created,
                updated_at=created,
            )
            session.add(run)
            session.flush()
            run_ids.append(run.id)

            # Leave index 0 with zero attempts to exercise runs without attempts.
            num_attempts = 0 if i == 0 else attempts_per_run
            for att_no in range(1, num_attempts + 1):
                session.add(
                    Attempt(
                        run_id=run.id,
                        attempt_no=att_no,
                        action="start" if att_no == 1 else "retry",
                        state="COMPLETED" if att_no == num_attempts else "FAILED",
                        compiled={"argv": ["wf", "run", str(i)], "attempt": att_no},
                        observation={"attempt_no": att_no},
                        created_at=created + timedelta(milliseconds=att_no),
                    )
                )

            session.add(
                Artifact(
                    project_id=project_id,
                    run_id=None if i == 0 else run.id,
                    kind="mesh",
                    relative_path=f"{prefix}-out-{i:03d}.obj",
                    sha256=f"{prefix[:1].encode().hex()}{i:062x}",
                    bytes=100 + i,
                    verified=True,
                    created_at=created,
                )
            )
        session.commit()
    return run_ids


def _seed_experiments(
    project_id: str,
    exp_count: int,
    trials_per_exp: int,
    *,
    prefix: str = "e",
) -> list[str]:
    base_time = datetime(2026, 2, 1, tzinfo=timezone.utc)
    exp_ids: list[str] = []
    with db.SessionLocal() as session:
        for e_idx in range(exp_count):
            exp_created = base_time + timedelta(seconds=e_idx)
            exp = Experiment(
                project_id=project_id,
                name=f"{prefix}-exp-{e_idx:03d}",
                state="RUNNING",
                frozen_inputs={"input_revisions": {}, "base_parameters": {"alpha": e_idx}},
                evaluation={"frozen": True, "metric": "dice"},
                plan={"recipe_id": "wf.run", "sweep": {}, "max_trials": trials_per_exp, "trials": trials_per_exp},
                created_by="dev",
                created_at=exp_created,
                updated_at=exp_created,
            )
            session.add(exp)
            session.flush()
            exp_ids.append(exp.id)

            for t_idx in range(trials_per_exp):
                t_created = exp_created + timedelta(milliseconds=t_idx)
                is_blocked = t_idx % 5 == 0
                run_id: str | None = None
                if not is_blocked:
                    run_state = "FAILED" if t_idx % 5 == 1 else "COMPLETED"
                    run = Run(
                        project_id=project_id,
                        name=f"{prefix}-exp-{e_idx:03d}-trial-{t_idx:03d}",
                        operation_id="wf.run",
                        request={},
                        frozen_request={"trial": t_idx, "__secret": "hidden"},
                        workspace_rel=f"workspaces/{prefix}-{e_idx}-{t_idx}",
                        state=run_state,
                        execution_state=run_state,
                        publication_state="PUBLISHED",
                        numerical_state="MEASURED",
                        physical_review="VALIDATED",
                        created_by="dev",
                        created_at=t_created,
                        updated_at=t_created,
                    )
                    session.add(run)
                    session.flush()
                    run_id = run.id
                    for att_no in (1, 2):
                        session.add(
                            Attempt(
                                run_id=run.id,
                                attempt_no=att_no,
                                action="start" if att_no == 1 else "retry",
                                state="COMPLETED" if att_no == 2 else "FAILED",
                                compiled={"trial": t_idx, "attempt": att_no},
                            )
                        )

                trial = ExperimentTrial(
                    experiment_id=exp.id,
                    run_id=run_id,
                    index=t_idx,
                    parameters={"lr": t_idx},
                    state="BLOCKED" if is_blocked else "QUEUED",
                    created_at=t_created,
                )
                session.add(trial)
                session.flush()

                if t_idx % 2 == 0:
                    # Insert two evaluations out of order to verify ORDER BY Evaluation.created_at.
                    session.add(
                        Evaluation(
                            trial_id=trial.id,
                            method="dice-late",
                            result={"order": 2},
                            created_by="dev",
                            created_at=t_created + timedelta(seconds=20),
                        )
                    )
                    session.add(
                        Evaluation(
                            trial_id=trial.id,
                            method="dice-early",
                            result={"order": 1},
                            created_by="dev",
                            created_at=t_created + timedelta(seconds=5),
                        )
                    )
        session.commit()
    return exp_ids


def test_list_runs_constant_queries_and_redaction(client, headers, project_id):
    # Empty page should not issue empty IN () clauses.
    with count_endpoint_queries() as empty_queries:
        empty_resp = client.get(f"/v1/projects/{project_id}/runs", headers=headers)
    assert empty_resp.status_code == 200
    assert empty_resp.json() == {"runs": [], "total": 0, "next_cursor": None}
    assert len(empty_queries) <= 4

    # Small dataset (5 runs, 2 attempts each)
    _seed_runs_and_artifacts(project_id, 5, attempts_per_run=2, prefix="small")
    with count_endpoint_queries() as small_queries:
        small_resp = client.get(f"/v1/projects/{project_id}/runs?limit=200", headers=headers)
    assert small_resp.status_code == 200
    assert len(small_resp.json()["runs"]) == 5
    assert len(small_queries) <= 4

    # Grow dataset significantly (30 more runs, 5 attempts each)
    _seed_runs_and_artifacts(project_id, 30, attempts_per_run=5, prefix="large")
    with count_endpoint_queries() as large_queries:
        large_resp = client.get(f"/v1/projects/{project_id}/runs?limit=200", headers=headers)
    assert large_resp.status_code == 200
    runs = large_resp.json()["runs"]
    assert len(runs) == 35
    assert len(large_queries) <= 4
    assert len(large_queries) == len(small_queries)

    # Verify attempt_count and latest_attempt accuracy (including zero-attempt runs)
    by_name = {item["name"]: item for item in runs}
    assert by_name["large-run-000"]["attempt_count"] == 0
    assert by_name["large-run-000"]["latest_attempt"] is None
    assert by_name["large-run-001"]["attempt_count"] == 5
    assert by_name["large-run-001"]["latest_attempt"]["attempt_no"] == 5
    assert by_name["large-run-001"]["frozen_request"] == {"public_param": 1}
    assert "__internal_secret" not in by_name["large-run-001"]["frozen_request"]
    assert by_name["large-run-001"]["latest_attempt"]["compiled"] == {"argv": ["wf", "run", "1"], "attempt": 5}

    # Verify viewer role-based redaction matches _run_payload rules
    with db.SessionLocal() as session:
        session.add(Membership(project_id=project_id, subject="viewer-user", role="viewer"))
        session.commit()
    viewer_headers = {"X-Studio-User": "viewer-user"}
    viewer_resp = client.get(f"/v1/projects/{project_id}/runs?limit=200", headers=viewer_headers)
    assert viewer_resp.status_code == 200
    viewer_by_name = {item["name"]: item for item in viewer_resp.json()["runs"]}
    assert viewer_by_name["large-run-001"]["frozen_request"] is None
    assert viewer_by_name["large-run-001"]["latest_attempt"]["compiled"] is None
    assert viewer_by_name["large-run-001"]["allowed_actions"] == []

    # Single-item run_dict matches batched serialization
    with db.SessionLocal() as session:
        sample = session.get(Run, by_name["large-run-001"]["id"])
        single = runs_service.run_dict(session, sample)
        batched = runs_service.run_page(session, [sample])[0]
        assert single == batched


def test_list_artifacts_constant_queries_and_parity(client, headers, project_id):
    # Empty page
    with count_endpoint_queries() as empty_queries:
        empty_resp = client.get(f"/v1/projects/{project_id}/artifacts", headers=headers)
    assert empty_resp.status_code == 200
    assert empty_resp.json() == {"artifacts": [], "next_cursor": None}
    assert len(empty_queries) <= 2

    # Small dataset (5 artifacts across distinct runs)
    _seed_runs_and_artifacts(project_id, 5, attempts_per_run=1, prefix="a")
    with count_endpoint_queries() as small_queries:
        small_resp = client.get(f"/v1/projects/{project_id}/artifacts?limit=200", headers=headers)
    assert small_resp.status_code == 200
    assert len(small_resp.json()["artifacts"]) == 5
    assert len(small_queries) <= 2

    # Large dataset (40 more artifacts across 40 distinct runs)
    _seed_runs_and_artifacts(project_id, 40, attempts_per_run=1, prefix="b")
    with count_endpoint_queries() as large_queries:
        large_resp = client.get(f"/v1/projects/{project_id}/artifacts?limit=200", headers=headers)
    assert large_resp.status_code == 200
    artifacts = large_resp.json()["artifacts"]
    assert len(artifacts) == 45
    assert len(large_queries) <= 2
    assert len(large_queries) == len(small_queries)

    by_path = {item["relative_path"]: item for item in artifacts}
    assert by_path["b-out-000.obj"]["run_id"] is None
    assert by_path["b-out-000.obj"]["run_name"] is None
    assert by_path["b-out-001.obj"]["run_name"] == "b-run-001"

    # Single-item artifact_dict matches batched serialization
    with db.SessionLocal() as session:
        sample = session.get(Artifact, by_path["b-out-001.obj"]["id"])
        assert artifacts_service.artifact_dict(session, sample) == artifacts_service.artifact_page(session, [sample])[0]


def test_experiments_comparison_and_experiment_runs_constant_queries(client, headers, project_id):
    # Empty experiments list
    with count_endpoint_queries() as empty_queries:
        empty_resp = client.get(f"/v1/projects/{project_id}/experiments", headers=headers)
    assert empty_resp.status_code == 200
    assert empty_resp.json() == {"experiments": [], "next_cursor": None}
    assert len(empty_queries) <= 4

    # Small dataset: 3 experiments with 5 trials each
    small_ids = _seed_experiments(project_id, 3, 5, prefix="s")
    with count_endpoint_queries() as small_list_q:
        resp_small = client.get(f"/v1/projects/{project_id}/experiments?limit=50", headers=headers)
    assert resp_small.status_code == 200
    assert len(resp_small.json()["experiments"]) == 3
    assert len(small_list_q) <= 4

    with count_endpoint_queries() as small_comp_q:
        comp_small = client.get(f"/v1/projects/{project_id}/experiments/{small_ids[0]}/comparison", headers=headers)
    assert comp_small.status_code == 200
    assert len(small_comp_q) <= 5

    with count_endpoint_queries() as small_runs_q:
        runs_small = client.get(f"/v1/projects/{project_id}/experiments/{small_ids[0]}/runs", headers=headers)
    assert runs_small.status_code == 200
    assert len(small_runs_q) <= 5

    # Larger dataset: 10 more experiments with 20 trials each
    large_ids = _seed_experiments(project_id, 10, 20, prefix="l")
    with count_endpoint_queries() as large_list_q:
        resp_large = client.get(f"/v1/projects/{project_id}/experiments?limit=50", headers=headers)
    assert resp_large.status_code == 200
    assert len(resp_large.json()["experiments"]) == 13
    assert len(large_list_q) <= 4
    assert len(large_list_q) == len(small_list_q)

    with count_endpoint_queries() as large_comp_q:
        comp_large = client.get(f"/v1/projects/{project_id}/experiments/{large_ids[0]}/comparison", headers=headers)
    assert comp_large.status_code == 200
    assert len(large_comp_q) <= 5
    assert len(large_comp_q) == len(small_comp_q)

    with count_endpoint_queries() as large_runs_q:
        runs_large = client.get(f"/v1/projects/{project_id}/experiments/{large_ids[0]}/runs", headers=headers)
    assert runs_large.status_code == 200
    assert len(large_runs_q) <= 5
    assert len(large_runs_q) == len(small_runs_q)

    # Verify comparison denominators, evaluation ordering, and trial coverage
    comp_body = comp_large.json()
    assert comp_body["denominators"] == {
        "planned": 20,
        "executed": 16,  # indices not divisible by 5
        "blocked": 4,  # indices 0, 5, 10, 15
        "with_evaluation": 10,  # even indices
        "empty_diagnostic": 8,  # 4 blocked + 4 failed (indices 1, 6, 11, 16)
    }
    first_trial = comp_body["trials"][0]
    assert [ev["method"] for ev in first_trial["evaluations"]] == ["dice-early", "dice-late"]

    # Verify single-item serializers match batched helpers
    with db.SessionLocal() as session:
        exp = session.get(Experiment, large_ids[0])
        assert (
            experiments_service.experiment_dict(session, exp) == experiments_service.experiment_page(session, [exp])[0]
        )


def test_experiments_and_experiment_runs_pagination(client, headers, project_id):
    exp_ids = _seed_experiments(project_id, 7, 10, prefix="p")

    # Limit > 200 is rejected by Query(ge=1, le=200) and capped by page_params
    assert client.get(f"/v1/projects/{project_id}/experiments?limit=201", headers=headers).status_code == 422
    assert (
        client.get(f"/v1/projects/{project_id}/experiments/{exp_ids[0]}/runs?limit=201", headers=headers).status_code
        == 422
    )
    assert page_params(500, None) == (200, 0)

    # Traverse all experiments with limit=3
    seen_exp_ids: list[str] = []
    cursor: str | None = None
    pages = 0
    while True:
        url = f"/v1/projects/{project_id}/experiments?limit=3"
        if cursor:
            url += f"&cursor={cursor}"
        resp = client.get(url, headers=headers)
        assert resp.status_code == 200
        body = resp.json()
        seen_exp_ids.extend(item["id"] for item in body["experiments"])
        cursor = body["next_cursor"]
        pages += 1
        if cursor is None:
            break
    assert pages == 3
    assert len(seen_exp_ids) == 7
    assert len(set(seen_exp_ids)) == 7
    # Reverse created_at order: last created experiment first
    assert seen_exp_ids == list(reversed(exp_ids))

    # Traverse all runs for an experiment (10 trials: 2 blocked without run_id -> 8 runs) with limit=3
    seen_run_names: list[str] = []
    cursor = None
    run_pages = 0
    while True:
        url = f"/v1/projects/{project_id}/experiments/{exp_ids[0]}/runs?limit=3"
        if cursor:
            url += f"&cursor={cursor}"
        resp = client.get(url, headers=headers)
        assert resp.status_code == 200
        body = resp.json()
        seen_run_names.extend(item["name"] for item in body["runs"])
        cursor = body["next_cursor"]
        run_pages += 1
        if cursor is None:
            break
    assert run_pages == 3
    assert len(seen_run_names) == 8
    assert len(set(seen_run_names)) == 8
    assert seen_run_names == [f"p-exp-000-trial-{idx:03d}" for idx in range(10) if idx % 5 != 0]
