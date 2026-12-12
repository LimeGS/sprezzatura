"""Worker-facing endpoints.

Workers hold a per-worker token issued at registration.  Registration itself
requires the deployment bootstrap token.  Only this API creates processes:
the worker agent receives a compiled argv and runs it through its restricted
launcher; the API never opens a container socket or spawns a solver.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Header, status

from ..auth import DbSession, require_worker
from ..errors import ApiError
from ..models import Worker
from ..schemas import WorkerRegister
from ..services import worker_service
from ..settings import settings

router = APIRouter(tags=["workers"])

WorkerToken = Annotated[str | None, Header(alias="X-Worker-Token")]
BootstrapToken = Annotated[str | None, Header(alias="X-Worker-Bootstrap")]


def current_worker(
    session: DbSession,
    token: WorkerToken = None,
) -> Worker:
    return require_worker(token, session)


WorkerAuth = Annotated[Worker, Depends(current_worker)]


@router.post("/workers/register", status_code=status.HTTP_201_CREATED)
def register(payload: WorkerRegister, session: DbSession) -> dict:
    worker, token = worker_service.register_worker(
        session,
        name=payload.name,
        hostname=payload.hostname,
        capabilities=payload.capabilities,
        bootstrap_token=payload.token,
        config=settings(),
    )
    return {
        "worker_id": worker.id,
        "name": worker.name,
        "token": token,
        "heartbeat_seconds": settings().run_heartbeat_seconds,
    }


@router.post("/workers/claim")
def claim(worker: WorkerAuth, session: DbSession) -> dict:
    assignment = worker_service.claim(session, worker=worker, config=settings())
    return {"assignment": assignment}


@router.post("/workers/attempts/{attempt_id}/heartbeat")
def heartbeat(attempt_id: str, payload: dict, worker: WorkerAuth, session: DbSession) -> dict:
    return worker_service.heartbeat(session, worker=worker, attempt_id=attempt_id, payload=payload or {})


@router.post("/workers/attempts/{attempt_id}/complete")
def complete(attempt_id: str, payload: dict, worker: WorkerAuth, session: DbSession) -> dict:
    exit_code = payload.get("exit_code")
    if exit_code is not None and not isinstance(exit_code, int):
        raise ApiError(422, "INVALID_EXIT_CODE", "exit_code must be an integer")
    return worker_service.complete(
        session,
        worker=worker,
        attempt_id=attempt_id,
        exit_code=exit_code,
        payload=payload or {},
        config=settings(),
    )


@router.get("/workers/attempts/{attempt_id}")
def attempt(attempt_id: str, worker: WorkerAuth, session: DbSession) -> dict:
    return worker_service.attempt_status(session, worker=worker, attempt_id=attempt_id)
