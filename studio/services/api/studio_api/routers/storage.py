"""Storage administration endpoints."""

from __future__ import annotations

from fastapi import APIRouter, status
from sqlalchemy import select

from ..auth import CurrentPrincipal, DbSession
from ..errors import ApiError
from ..models import Pin, StorageReservation
from ..schemas import PinCreate, ReservationCreate, RetentionApply, RetentionPreview
from ..services import storage_admin
from ..settings import settings
from .deps import AdminProject, CorrelationId, OperatorProject, ViewerProject, include_paths

router = APIRouter(tags=["storage"])


@router.get("/projects/{project_id}/storage/roots")
def roots(context: ViewerProject, session: DbSession) -> dict:
    return {
        "roots": storage_admin.roots_payload(session, context.project.id, include_paths=include_paths(context.role)),
        "usage": storage_admin.project_usage(session, context.project.id),
    }


@router.get("/projects/{project_id}/storage/reservations")
def reservations(context: ViewerProject, session: DbSession) -> dict:
    rows = list(
        session.scalars(
            select(StorageReservation)
            .where(StorageReservation.project_id == context.project.id)
            .order_by(StorageReservation.created_at.desc())
        )
    )
    return {
        "reservations": [
            {
                "id": row.id,
                "run_id": row.run_id,
                "bytes": row.bytes,
                "state": row.state,
                "created_at": row.created_at.isoformat(),
                "released_at": row.released_at.isoformat() if row.released_at else None,
                "expires_at": row.expires_at.isoformat() if row.expires_at else None,
            }
            for row in rows
        ]
    }


@router.post("/projects/{project_id}/storage/reservations", status_code=status.HTTP_201_CREATED)
def create_reservation(
    payload: ReservationCreate,
    context: OperatorProject,
    session: DbSession,
    principal: CurrentPrincipal,
    x_correlation_id: CorrelationId = None,
) -> dict:
    record = storage_admin.reserve(
        session,
        project_id=context.project.id,
        actor=principal.subject,
        payload=payload,
        correlation_id=x_correlation_id or "",
    )
    return {
        "id": record.id,
        "run_id": record.run_id,
        "bytes": record.bytes,
        "state": record.state,
        "expires_at": record.expires_at.isoformat() if record.expires_at else None,
    }


@router.delete("/projects/{project_id}/storage/reservations/{reservation_id}")
def release_reservation(
    reservation_id: str,
    context: OperatorProject,
    session: DbSession,
    principal: CurrentPrincipal,
    x_correlation_id: CorrelationId = None,
) -> dict:
    record = storage_admin.release(
        session,
        project_id=context.project.id,
        reservation_id=reservation_id,
        actor=principal.subject,
        correlation_id=x_correlation_id or "",
    )
    return {"id": record.id, "state": record.state}


@router.get("/projects/{project_id}/storage/pins")
def pins(context: ViewerProject, session: DbSession) -> dict:
    rows = list(session.scalars(select(Pin).where(Pin.project_id == context.project.id)))
    return {
        "pins": [
            {
                "id": row.id,
                "revision_id": row.revision_id,
                "reason": row.reason,
                "created_by": row.created_by,
                "created_at": row.created_at.isoformat(),
            }
            for row in rows
        ]
    }


@router.post("/projects/{project_id}/storage/pins", status_code=status.HTTP_201_CREATED)
def create_pin(
    payload: PinCreate,
    context: OperatorProject,
    session: DbSession,
    principal: CurrentPrincipal,
    x_correlation_id: CorrelationId = None,
) -> dict:
    pin = storage_admin.create_pin(
        session,
        project_id=context.project.id,
        actor=principal.subject,
        payload=payload,
        correlation_id=x_correlation_id or "",
    )
    return {
        "id": pin.id,
        "revision_id": pin.revision_id,
        "reason": pin.reason,
        "created_at": pin.created_at.isoformat(),
    }


@router.delete("/projects/{project_id}/storage/pins/{pin_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_pin(
    pin_id: str,
    context: OperatorProject,
    session: DbSession,
    principal: CurrentPrincipal,
    x_correlation_id: CorrelationId = None,
) -> None:
    storage_admin.delete_pin(
        session,
        project_id=context.project.id,
        pin_id=pin_id,
        actor=principal.subject,
        correlation_id=x_correlation_id or "",
    )


@router.post("/projects/{project_id}/storage/retention/preview")
def retention_preview(
    payload: RetentionPreview, context: ViewerProject, session: DbSession, principal: CurrentPrincipal
) -> dict:
    grace = payload.grace_days if payload.grace_days is not None else settings().retention_grace_days
    return storage_admin.retention_preview(
        session,
        project_id=context.project.id,
        grace_days=grace,
        include_cache=payload.include_cache and principal.is_admin,
        allow_global_cache=principal.is_admin,
        include_paths=include_paths(context.role),
    )


@router.post("/projects/{project_id}/storage/retention/apply")
def retention_apply(
    payload: RetentionApply,
    context: AdminProject,
    session: DbSession,
    principal: CurrentPrincipal,
    x_correlation_id: CorrelationId = None,
) -> dict:
    if payload.include_cache and not principal.is_admin:
        raise ApiError(403, "FORBIDDEN", "studio admin role required for global cache cleanup")
    grace = payload.grace_days if payload.grace_days is not None else settings().retention_grace_days
    return storage_admin.apply_retention(
        session,
        project_id=context.project.id,
        actor=principal.subject,
        grace_days=grace,
        include_cache=payload.include_cache,
        correlation_id=x_correlation_id or "",
        allow_global_cache=principal.is_admin,
    )
