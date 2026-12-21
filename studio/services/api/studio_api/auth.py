"""OIDC/dev authentication and project-scoped RBAC."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, Header, Request
from fastapi.security.utils import get_authorization_scheme_param
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from .db import SessionLocal
from .errors import ApiError
from .models import Membership, Project, User
from .settings import Settings, settings

ROLE_RANK = {"viewer": 1, "operator": 2, "admin": 3}


@dataclass(frozen=True)
class Principal:
    subject: str
    email: str | None = None
    display_name: str | None = None
    is_admin: bool = False
    auth_mode: str = "dev"


@lru_cache(maxsize=4)
def _jwks(issuer: str):
    import jwt

    return jwt.PyJWKClient(settings().oidc_jwks_url or issuer.rstrip("/") + "/.well-known/jwks.json")


def _verify_oidc(token: str, config: Settings) -> Principal:
    import jwt

    if not (config.oidc_issuer and config.oidc_audience):
        raise ApiError(500, "AUTH_MISCONFIGURED", "OIDC issuer/audience are not configured")
    try:
        key = _jwks(config.oidc_issuer).get_signing_key_from_jwt(token)
        claims = jwt.decode(
            token,
            key.key,
            algorithms=["RS256", "ES256"],
            issuer=config.oidc_issuer,
            audience=config.oidc_audience,
            options={"require": ["exp", "iat", "sub", "iss", "aud"]},
        )
    except Exception as error:
        raise ApiError(401, "UNAUTHENTICATED", "invalid bearer token") from error
    groups = claims.get("groups") or claims.get("roles") or []
    if isinstance(groups, str):
        groups = [groups]
    is_admin = bool(
        config.oidc_admin_group
        and isinstance(groups, list)
        and all(isinstance(group, str) for group in groups)
        and config.oidc_admin_group in groups
    )
    return Principal(
        subject=str(claims["sub"]),
        email=claims.get("email"),
        display_name=claims.get("name"),
        is_admin=is_admin,
        auth_mode="oidc",
    )


def current_principal(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> Principal:
    config = settings()
    if config.auth_mode == "dev":
        subject = request.headers.get("X-Studio-User") or config.dev_user
        if not subject or len(subject) > 200:
            raise ApiError(401, "UNAUTHENTICATED", "missing development subject")
        return Principal(subject=subject, display_name=subject, is_admin=config.dev_admin, auth_mode="dev")
    scheme, token = get_authorization_scheme_param(authorization or "")
    if scheme.lower() != "bearer" or not token:
        raise ApiError(401, "UNAUTHENTICATED", "bearer token required", allowed_actions=["authenticate"])
    return _verify_oidc(token, config)


def get_db(request: Request):
    session = SessionLocal()
    session.info["correlation_id"] = getattr(request.state, "correlation_id", None)
    request.state.db_session = session
    try:
        yield session
        session.commit()
    except BaseException:
        session.rollback()
        raise
    finally:
        session.close()


DbSession = Annotated[Session, Depends(get_db)]
CurrentPrincipal = Annotated[Principal, Depends(current_principal)]


def upsert_user(session: Session, principal: Principal) -> User:
    lookup = select(User).where(User.subject == principal.subject)
    user = session.scalar(lookup)
    if user is None:
        # Concurrent first requests can both miss the same subject. Resolve
        # only that conflict, without rolling back the request transaction.
        insert = {"postgresql": postgres_insert, "sqlite": sqlite_insert}[session.get_bind().dialect.name]
        statement = insert(User).values(
            subject=principal.subject,
            email=principal.email,
            display_name=principal.display_name,
            is_admin=principal.is_admin,
        )
        session.execute(statement.on_conflict_do_nothing(index_elements=[User.subject]))
        user = session.scalars(lookup).one()
    user.email = principal.email or user.email
    user.display_name = principal.display_name or user.display_name
    user.is_admin = principal.is_admin or user.is_admin
    return user


def project_role(session: Session, principal: Principal, project_id: str) -> str | None:
    membership = session.scalar(
        select(Membership).where(Membership.project_id == project_id, Membership.subject == principal.subject)
    )
    return membership.role if membership else None


def effective_project_role(principal: Principal, membership: str | None) -> str | None:
    return "admin" if principal.is_admin and membership is None else membership


def require_project(
    session: Session, principal: Principal, project_id: str, minimum: str = "viewer"
) -> tuple[Project, str]:
    project = session.get(Project, project_id)
    if project is None:
        raise ApiError(404, "PROJECT_NOT_FOUND", "project not found")
    role = effective_project_role(principal, project_role(session, principal, project_id))
    if role is None:
        raise ApiError(403, "FORBIDDEN", "not a member of this project")
    if ROLE_RANK.get(role, 0) < ROLE_RANK[minimum]:
        raise ApiError(403, "FORBIDDEN", f"{minimum} role required", allowed_actions=[])
    return project, role


def require_worker(token: str | None, session: Session):
    import hashlib

    from .models import Worker

    if not token:
        raise ApiError(401, "WORKER_UNAUTHENTICATED", "worker token required")
    digest = hashlib.sha256(token.encode()).hexdigest()
    worker = session.scalar(select(Worker).where(Worker.token_hash == digest))
    if worker is None:
        raise ApiError(401, "WORKER_UNAUTHENTICATED", "unknown worker token")
    return worker
