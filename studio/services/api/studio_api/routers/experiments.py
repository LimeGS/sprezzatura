"""Experiments, sweeps and independent evaluation."""

from __future__ import annotations

from fastapi import APIRouter, Header, status
from sqlalchemy import select

from ..auth import CurrentPrincipal, DbSession
from ..errors import ApiError
from ..models import Experiment, ExperimentTrial, Run
from ..schemas import EvaluationCreate, ExperimentCreate
from ..services import experiments as experiments_service
from ..services.runs import check_recipe_role, run_dict
from ..settings import settings
from .deps import OperatorProject, ViewerProject

router = APIRouter(tags=["experiments"])


@router.get("/projects/{project_id}/experiments")
def list_experiments(context: ViewerProject, session: DbSession) -> dict:
    rows = list(
        session.scalars(
            select(Experiment).where(Experiment.project_id == context.project.id).order_by(Experiment.created_at.desc())
        )
    )
    return {"experiments": [experiments_service.experiment_dict(session, row) for row in rows]}


@router.post("/projects/{project_id}/experiments", status_code=status.HTTP_201_CREATED)
def create_experiment(
    payload: ExperimentCreate,
    context: OperatorProject,
    session: DbSession,
    principal: CurrentPrincipal,
    x_correlation_id: str | None = Header(default=None),
) -> dict:
    check_recipe_role(payload.recipe_id, context.role)
    experiment = experiments_service.create_experiment(
        session,
        project_id=context.project.id,
        actor=principal.subject,
        payload=payload,
        config=settings(),
        correlation_id=x_correlation_id or "",
    )
    return experiments_service.experiment_dict(session, experiment)


@router.get("/projects/{project_id}/experiments/{experiment_id}")
def get_experiment(experiment_id: str, context: ViewerProject, session: DbSession) -> dict:
    experiment = session.get(Experiment, experiment_id)
    if experiment is None or experiment.project_id != context.project.id:
        raise ApiError(404, "EXPERIMENT_NOT_FOUND", "experiment not found")
    return experiments_service.experiment_dict(session, experiment)


@router.post("/projects/{project_id}/experiments/{experiment_id}/launch", status_code=status.HTTP_202_ACCEPTED)
def launch_experiment(
    experiment_id: str,
    context: OperatorProject,
    session: DbSession,
    principal: CurrentPrincipal,
    x_correlation_id: str | None = Header(default=None),
) -> dict:
    created = experiments_service.launch_experiment(
        session,
        project_id=context.project.id,
        actor=principal.subject,
        role=context.role,
        experiment_id=experiment_id,
        config=settings(),
        correlation_id=x_correlation_id or "",
    )
    return {"created": created, "count": len(created)}


@router.get("/projects/{project_id}/experiments/{experiment_id}/comparison")
def comparison(experiment_id: str, context: ViewerProject, session: DbSession) -> dict:
    experiment = session.get(Experiment, experiment_id)
    if experiment is None or experiment.project_id != context.project.id:
        raise ApiError(404, "EXPERIMENT_NOT_FOUND", "experiment not found")
    return experiments_service.comparison(session, experiment)


@router.post(
    "/projects/{project_id}/experiments/{experiment_id}/trials/{trial_id}/evaluations",
    status_code=status.HTTP_201_CREATED,
)
def add_evaluation(
    experiment_id: str,
    trial_id: str,
    payload: EvaluationCreate,
    context: OperatorProject,
    session: DbSession,
    principal: CurrentPrincipal,
    x_correlation_id: str | None = Header(default=None),
) -> dict:
    trial = session.get(ExperimentTrial, trial_id)
    if trial is None or trial.experiment_id != experiment_id:
        raise ApiError(404, "TRIAL_NOT_FOUND", "trial not found")
    evaluation = experiments_service.add_evaluation(
        session,
        project_id=context.project.id,
        actor=principal.subject,
        trial_id=trial_id,
        method=payload.method,
        result=payload.result,
        correlation_id=x_correlation_id or "",
    )
    return {
        "id": evaluation.id,
        "trial_id": evaluation.trial_id,
        "method": evaluation.method,
        "result": evaluation.result,
        "created_at": evaluation.created_at.isoformat(),
    }


@router.get("/projects/{project_id}/experiments/{experiment_id}/runs")
def experiment_runs(experiment_id: str, context: ViewerProject, session: DbSession) -> dict:
    experiment = session.get(Experiment, experiment_id)
    if experiment is None or experiment.project_id != context.project.id:
        raise ApiError(404, "EXPERIMENT_NOT_FOUND", "experiment not found")
    trials = list(session.scalars(select(ExperimentTrial).where(ExperimentTrial.experiment_id == experiment.id)))
    runs = []
    for trial in trials:
        run = session.get(Run, trial.run_id) if trial.run_id else None
        if run is not None:
            runs.append(run_dict(session, run))
    return {"runs": runs}
