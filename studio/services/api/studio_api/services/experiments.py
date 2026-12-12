"""Bounded experiments: frozen inputs, sweep plans, independent evaluation."""

from __future__ import annotations

from itertools import product

from sqlalchemy import select
from sqlalchemy.orm import Session
from studio_contracts.digests import digest

from ..audit import audit, emit
from ..errors import ApiError
from ..models import Evaluation, Experiment, ExperimentTrial, Run
from ..schemas import ExperimentCreate, RunCreate
from ..settings import Settings
from .runs import check_recipe_role, create_run


def create_experiment(
    session: Session,
    *,
    project_id: str,
    actor: str,
    payload: ExperimentCreate,
    config: Settings,
    correlation_id: str,
) -> Experiment:
    if not payload.sweep:
        combinations = [{}]
    else:
        keys = sorted(payload.sweep)
        values = [payload.sweep[key] for key in keys]
        total = 1
        for item in values:
            total *= max(len(item), 1)
        if total > payload.max_trials:
            raise ApiError(
                422,
                "SWEEP_TOO_LARGE",
                f"the sweep expands to {total} trials, above the declared maximum of {payload.max_trials}",
                reason_details={"max_trials": payload.max_trials, "expanded": total},
            )
        combinations = [dict(zip(keys, combo)) for combo in product(*values)]
    experiment = Experiment(
        project_id=project_id,
        name=payload.name,
        state="FROZEN",
        frozen_inputs={"input_revisions": payload.frozen_inputs, "base_parameters": payload.base_parameters},
        evaluation={**payload.evaluation, "frozen": True},
        plan={
            "recipe_id": payload.recipe_id,
            "sweep": payload.sweep,
            "max_trials": payload.max_trials,
            "budget_seconds": payload.budget_seconds,
            "trials": len(combinations),
        },
        created_by=actor,
    )
    session.add(experiment)
    session.flush()
    for index, combination in enumerate(combinations):
        parameters = {**payload.base_parameters, **combination}
        session.add(
            ExperimentTrial(
                experiment_id=experiment.id,
                index=index,
                parameters=parameters,
                state="PLANNED",
            )
        )
    audit(
        session,
        project_id=project_id,
        actor=actor,
        action="experiment.create",
        object_type="experiment",
        object_id=experiment.id,
        detail={"trials": len(combinations)},
        correlation_id=correlation_id,
    )
    return experiment


def launch_experiment(
    session: Session,
    *,
    project_id: str,
    actor: str,
    role: str,
    experiment_id: str,
    config: Settings,
    correlation_id: str,
) -> list[dict]:
    experiment = session.get(Experiment, experiment_id)
    if experiment is None or experiment.project_id != project_id:
        raise ApiError(404, "EXPERIMENT_NOT_FOUND", "experiment not found")
    check_recipe_role((experiment.plan or {}).get("recipe_id"), role)
    if experiment.state != "FROZEN":
        raise ApiError(409, "EXPERIMENT_NOT_FROZEN", f"experiment is {experiment.state}")
    frozen_inputs = (experiment.frozen_inputs or {}).get("input_revisions") or {}
    trials = list(
        session.scalars(
            select(ExperimentTrial)
            .where(ExperimentTrial.experiment_id == experiment.id)
            .order_by(ExperimentTrial.index)
        )
    )
    created = []
    for trial in trials:
        if trial.state != "PLANNED":
            continue
        run_payload = RunCreate(
            name=f"{experiment.name} · trial {trial.index}",
            recipe_id=(experiment.plan or {}).get("recipe_id"),
            parameters=trial.parameters,
            input_revisions=frozen_inputs,
        )
        try:
            run, _plan = create_run(
                session,
                project_id=project_id,
                actor=actor,
                payload=run_payload,
                config=config,
                correlation_id=correlation_id,
            )
        except ApiError as error:
            trial.state = "BLOCKED"
            trial.parameters = {**trial.parameters, "__preflight_error": error.message}
            continue
        trial.run_id = run.id
        trial.state = "QUEUED"
        created.append({"trial": trial.index, "run_id": run.id})
    experiment.state = "RUNNING" if created else "BLOCKED"
    emit(
        session,
        project_id=project_id,
        run_id=None,
        type="experiment.launched",
        payload={"experiment": experiment.id, "trials": len(created)},
    )
    audit(
        session,
        project_id=project_id,
        actor=actor,
        action="experiment.launch",
        object_type="experiment",
        object_id=experiment.id,
        detail={"created": len(created)},
        correlation_id=correlation_id,
    )
    return created


def experiment_dict(session: Session, experiment: Experiment) -> dict:
    trials = list(
        session.scalars(
            select(ExperimentTrial)
            .where(ExperimentTrial.experiment_id == experiment.id)
            .order_by(ExperimentTrial.index)
        )
    )
    return {
        "id": experiment.id,
        "project_id": experiment.project_id,
        "name": experiment.name,
        "state": experiment.state,
        "frozen_inputs": experiment.frozen_inputs,
        "evaluation": experiment.evaluation,
        "plan": experiment.plan,
        "created_by": experiment.created_by,
        "created_at": experiment.created_at.isoformat(),
        "trials": [trial_dict(session, trial) for trial in trials],
        "coverage": {
            "planned": len(trials),
            "queued": sum(1 for trial in trials if trial.state == "QUEUED"),
            "blocked": sum(1 for trial in trials if trial.state == "BLOCKED"),
        },
    }


def trial_dict(session: Session, trial: ExperimentTrial) -> dict:
    run = session.get(Run, trial.run_id) if trial.run_id else None
    evaluations = list(
        session.scalars(select(Evaluation).where(Evaluation.trial_id == trial.id).order_by(Evaluation.created_at))
    )
    return {
        "id": trial.id,
        "index": trial.index,
        "state": trial.state,
        "parameters": trial.parameters,
        "run_id": trial.run_id,
        "run_state": run.state if run else None,
        "execution_state": run.execution_state if run else None,
        "numerical_state": run.numerical_state if run else None,
        "physical_review": run.physical_review if run else None,
        "evaluations": [
            {"id": item.id, "method": item.method, "result": item.result, "created_at": item.created_at.isoformat()}
            for item in evaluations
        ],
    }


def add_evaluation(
    session: Session,
    *,
    project_id: str,
    actor: str,
    trial_id: str,
    method: str,
    result: dict,
    correlation_id: str,
) -> Evaluation:
    trial = session.get(ExperimentTrial, trial_id)
    experiment = session.get(Experiment, trial.experiment_id) if trial else None
    if trial is None or experiment is None or experiment.project_id != project_id:
        raise ApiError(404, "TRIAL_NOT_FOUND", "trial not found")
    if not (experiment.evaluation or {}).get("frozen"):
        raise ApiError(409, "EVALUATION_NOT_FROZEN", "the evaluation protocol must be frozen before results")
    evaluation = Evaluation(trial_id=trial.id, method=method, result=result, created_by=actor)
    session.add(evaluation)
    audit(
        session,
        project_id=project_id,
        actor=actor,
        action="evaluation.create",
        object_type="trial",
        object_id=trial.id,
        detail={"method": method, "result_digest": digest(result)},
        correlation_id=correlation_id,
    )
    session.flush()  # the response reads the generated id and created_at
    return evaluation


def comparison(session: Session, experiment: Experiment) -> dict:
    trials = list(
        session.scalars(
            select(ExperimentTrial)
            .where(ExperimentTrial.experiment_id == experiment.id)
            .order_by(ExperimentTrial.index)
        )
    )
    rows = [trial_dict(session, trial) for trial in trials]
    denominators = {
        "planned": len(rows),
        "executed": sum(1 for row in rows if row["state"] == "QUEUED"),
        "blocked": sum(1 for row in rows if row["state"] == "BLOCKED"),
        "with_evaluation": sum(1 for row in rows if row["evaluations"]),
        "empty_diagnostic": sum(
            1 for row in rows if (row.get("run_state") in {"PARTIAL", "BLOCKED", "FAILED"} or row["state"] == "BLOCKED")
        ),
    }
    return {
        "experiment_id": experiment.id,
        "evaluation_protocol": experiment.evaluation,
        "denominators": denominators,
        "trials": rows,
        "notice": "Failed, blocked and empty trials stay in the denominator.",
    }
