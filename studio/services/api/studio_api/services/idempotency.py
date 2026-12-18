"""Idempotency records for mutating endpoints."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..errors import ApiError
from ..models import IdempotencyRecord


def lookup(session: Session, scope: str, key: str | None, request_digest: str) -> IdempotencyRecord | None:
    if not key:
        return None
    existing = session.scalar(
        select(IdempotencyRecord).where(IdempotencyRecord.scope == scope, IdempotencyRecord.key == key)
    )
    if existing is None:
        return None
    if existing.request_digest != request_digest:
        raise ApiError(409, "IDEMPOTENCY_CONFLICT", "the same idempotency key was used with a different payload")
    return existing


def begin(session: Session, scope: str, key: str | None, request_digest: str) -> IdempotencyRecord | None:
    existing = lookup(session, scope, key, request_digest)
    if existing is not None:
        if existing.response:
            return existing
        raise ApiError(409, "IDEMPOTENCY_RACE", "another request with this key is in flight")
    if not key:
        return None
    if session.get_bind().dialect.name == "sqlite":
        # A first SAVEPOINT in sqlite3 legacy mode commits on RELEASE.
        connection = session.connection()
        if not connection.connection.driver_connection.in_transaction:
            connection.exec_driver_sql("BEGIN IMMEDIATE")
    record = IdempotencyRecord(
        scope=scope,
        key=key,
        request_digest=request_digest,
        response_code=202,
        response={},
    )
    try:
        with session.begin_nested():
            session.add(record)
            session.flush()
    except IntegrityError:
        existing = lookup(session, scope, key, request_digest)
        if existing is None or not existing.response:
            raise ApiError(409, "IDEMPOTENCY_RACE", "another request with this key is in flight")
        return existing
    return record


def store(
    session: Session,
    record: IdempotencyRecord | None,
    *,
    response_code: int,
    response: dict,
    resource_type: str,
    resource_id: str,
) -> None:
    if record is None:
        return
    record.response_code = response_code
    record.response = response
    record.resource_type = resource_type
    record.resource_id = resource_id
