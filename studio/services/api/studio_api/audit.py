"""Audit and durable event helpers."""

from __future__ import annotations

import uuid

from sqlalchemy.orm import Session

from .models import AuditEvent, Event


def audit(
    session: Session,
    *,
    project_id: str | None,
    actor: str,
    action: str,
    object_type: str,
    object_id: str,
    detail: dict | None = None,
    correlation_id: str | None = None,
) -> AuditEvent:
    record = AuditEvent(
        project_id=project_id,
        actor=actor,
        action=action,
        object_type=object_type,
        object_id=object_id,
        detail=detail or {},
        correlation_id=correlation_id or session.info.get("correlation_id") or uuid.uuid4().hex,
    )
    session.add(record)
    return record


def emit(
    session: Session,
    *,
    project_id: str,
    run_id: str | None,
    attempt_id: str | None = None,
    type: str,
    payload: dict | None = None,
) -> Event:
    event = Event(
        project_id=project_id,
        run_id=run_id,
        attempt_id=attempt_id,
        type=type,
        payload=payload or {},
    )
    session.add(event)
    session.flush()
    return event


def serialize_event(event: Event) -> dict:
    return {
        "id": event.id,
        "project_id": event.project_id,
        "run_id": event.run_id,
        "attempt_id": event.attempt_id,
        "type": event.type,
        "payload": event.payload,
        "created_at": event.created_at.isoformat() if event.created_at else None,
    }
