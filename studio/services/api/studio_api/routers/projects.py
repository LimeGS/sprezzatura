"""Projects, memberships and capability discovery."""

from __future__ import annotations

import hashlib
import socket

from fastapi import APIRouter, status
from sqlalchemy import select
from studio_adapters.recipes import RECIPES, recipe_payload
from studio_adapters.registry import registry
from studio_contracts.snapshot import load_contract

from ..audit import audit
from ..auth import CurrentPrincipal, DbSession, effective_project_role, upsert_user
from ..errors import ApiError
from ..models import Membership, Project
from ..schemas import MembershipCreate, MembershipUpdate, ProjectCreate
from ..services.capabilities import host_accelerators
from ..settings import settings
from .deps import AdminProject, ViewerProject

router = APIRouter(tags=["projects"])


def project_dict(project: Project, role: str | None = None) -> dict:
    return {
        "id": project.id,
        "slug": project.slug,
        "name": project.name,
        "description": project.description,
        "created_by": project.created_by,
        "created_at": project.created_at.isoformat(),
        "role": role,
    }


def native_catalog():
    from sprezzatura.worker import capabilities, digest, encode

    from .engine import StartEngine

    operations = [
        {
            "operation_id": "sprezzatura." + operation["invocation"].replace(" ", "_"),
            **operation,
            "classification": "native",
            "execution": "start_engine_run",
        }
        for operation in capabilities()
    ]
    schema = StartEngine.model_json_schema()
    return {
        "contract_digest": digest(encode({"operations": operations, "schema": schema})),
        "operations": operations,
        "request_schema": schema,
        "runtime_identity": {
            "binary_sha256": settings().engine_sha256,
            "cuda_sha256": settings().engine_cuda_sha256,
            "surface_cuda_sha256": settings().engine_surface_cuda_sha256,
            "cudss_sha256": settings().engine_cudss_sha256,
            "provider_sha256": settings().engine_provider_sha256,
        },
    }


@router.get("/capabilities")
def capabilities(session: DbSession, principal: CurrentPrincipal) -> dict:
    if settings().native_only:
        from sprezzatura.worker import QueueError

        from ..services.engine import queue
        from .admin import native_worker_status

        catalog = native_catalog()
        try:
            worker = queue()
            runtime = worker.check_runtime()
            runtime["worker_status"] = native_worker_status(worker.root / "pending")
        except (ApiError, QueueError, OSError):
            runtime = {"worker_status": "UNKNOWN", "release_qualified": False}
        return {
            "contract_digest": catalog["contract_digest"],
            "runtime_identity": catalog["runtime_identity"],
            "engine": {"operation_count": len(catalog["operations"]), "queue": "native", **runtime},
            "operation_categories": ["native"],
            "recipe_count": len(catalog["operations"]),
        }
    contract = load_contract()
    snapshot = contract.data
    runtime = snapshot.get("runtime") or {}
    return {
        "contract_digest": contract.digest,
        "runtime_identity": snapshot.get("runtime_identity"),
        "cli": {
            "commit": (snapshot.get("cli") or {}).get("git", {}).get("commit"),
            "dirty": (snapshot.get("cli") or {}).get("git", {}).get("dirty"),
            "operation_count": len(contract.operations),
        },
        "core": (snapshot.get("core") or {}),
        # The snapshot was captured on the build host; badges describe this API host.
        "accelerators": host_accelerators(),
        "native_tools": runtime.get("native"),
        "declared_but_absent": runtime.get("declared_but_absent"),
        "operation_categories": sorted({op["classification"] for op in snapshot["operations"]}),
        "recipe_count": len(RECIPES),
    }


@router.get("/operations")
def operations() -> dict:
    if settings().native_only:
        return {**native_catalog(), "instance_sha256": hashlib.sha256(socket.gethostname().encode()).hexdigest()}
    contract = load_contract()
    return {
        "contract_digest": contract.digest,
        "native_operations": native_catalog()["operations"],
        "operations": [
            {
                "operation_id": operation["operation_id"],
                "cli_path": operation["invocation"],
                "classification": operation["classification"],
                "description": operation.get("description"),
                "parameters": operation["parameters"],
                "mutually_exclusive_groups": operation.get("mutually_exclusive_groups"),
                "source": operation.get("source"),
                "execution": operation.get("execution"),
            }
            for operation in contract.data["operations"]
        ],
        "coverage": registry().coverage_rows(),
    }


@router.get("/recipes")
def recipes() -> dict:
    return {"recipes": [recipe_payload(recipe) for recipe in RECIPES.values()]}


@router.get("/recipes/{recipe_id}")
def recipe_detail(recipe_id: str) -> dict:
    from studio_adapters.recipes import get_recipe

    try:
        return recipe_payload(get_recipe(recipe_id))
    except KeyError as error:
        raise ApiError(404, "RECIPE_NOT_FOUND", "recipe not found") from error


@router.get("/projects")
def list_projects(session: DbSession, principal: CurrentPrincipal) -> dict:
    upsert_user(session, principal)
    rows = (
        select(Project, Membership.role)
        .join(
            Membership,
            (Project.id == Membership.project_id) & (Membership.subject == principal.subject),
            isouter=principal.is_admin,
        )
        .order_by(Project.name, Project.id)
    )
    return {
        "projects": [
            project_dict(project, effective_project_role(principal, role)) for project, role in session.execute(rows)
        ]
    }


@router.post("/projects", status_code=status.HTTP_201_CREATED)
def create_project(payload: ProjectCreate, session: DbSession, principal: CurrentPrincipal) -> dict:
    upsert_user(session, principal)
    if session.scalar(select(Project).where(Project.slug == payload.slug)) is not None:
        raise ApiError(409, "PROJECT_SLUG_TAKEN", "project slug already exists")
    project = Project(
        slug=payload.slug,
        name=payload.name,
        description=payload.description,
        created_by=principal.subject,
    )
    session.add(project)
    session.flush()
    session.add(Membership(project_id=project.id, subject=principal.subject, role="admin"))
    audit(
        session,
        project_id=project.id,
        actor=principal.subject,
        action="project.create",
        object_type="project",
        object_id=project.id,
        detail={"slug": project.slug},
    )
    return project_dict(project, "admin")


@router.get("/projects/{project_id}")
def get_project(context: ViewerProject, session: DbSession) -> dict:
    return project_dict(context.project, context.role)


@router.get("/projects/{project_id}/memberships")
def list_memberships(context: AdminProject, session: DbSession) -> dict:
    rows = list(session.scalars(select(Membership).where(Membership.project_id == context.project.id)))
    return {
        "memberships": [
            {
                "id": row.id,
                "subject": row.subject,
                "role": row.role,
                "created_at": row.created_at.isoformat(),
            }
            for row in rows
        ]
    }


@router.post("/projects/{project_id}/memberships", status_code=status.HTTP_201_CREATED)
def add_membership(
    payload: MembershipCreate, context: AdminProject, session: DbSession, principal: CurrentPrincipal
) -> dict:
    existing = session.scalar(
        select(Membership).where(Membership.project_id == context.project.id, Membership.subject == payload.subject)
    )
    if existing is not None:
        raise ApiError(409, "MEMBERSHIP_EXISTS", "subject already belongs to the project")
    row = Membership(project_id=context.project.id, subject=payload.subject, role=payload.role)
    session.add(row)
    session.flush()  # assign the id before the audit row references it
    audit(
        session,
        project_id=context.project.id,
        actor=principal.subject,
        action="membership.create",
        object_type="membership",
        object_id=row.id,
        detail={"subject": payload.subject, "role": payload.role},
    )
    session.flush()
    return {"id": row.id, "subject": row.subject, "role": row.role}


@router.patch("/projects/{project_id}/memberships/{membership_id}")
def update_membership(
    membership_id: str,
    payload: MembershipUpdate,
    context: AdminProject,
    session: DbSession,
    principal: CurrentPrincipal,
) -> dict:
    row = session.get(Membership, membership_id)
    if row is None or row.project_id != context.project.id:
        raise ApiError(404, "MEMBERSHIP_NOT_FOUND", "membership not found")
    row.role = payload.role
    audit(
        session,
        project_id=context.project.id,
        actor=principal.subject,
        action="membership.update",
        object_type="membership",
        object_id=row.id,
        detail={"role": payload.role},
    )
    return {"id": row.id, "subject": row.subject, "role": row.role}


@router.delete("/projects/{project_id}/memberships/{membership_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_membership(
    membership_id: str, context: AdminProject, session: DbSession, principal: CurrentPrincipal
) -> None:
    row = session.get(Membership, membership_id)
    if row is None or row.project_id != context.project.id:
        raise ApiError(404, "MEMBERSHIP_NOT_FOUND", "membership not found")
    if row.subject == context.project.created_by and row.role == "admin":
        remaining = [
            item
            for item in session.scalars(select(Membership).where(Membership.project_id == context.project.id))
            if item.id != row.id and item.role == "admin"
        ]
        if not remaining:
            raise ApiError(409, "LAST_ADMIN", "the project must keep at least one admin")
    session.delete(row)
    audit(
        session,
        project_id=context.project.id,
        actor=principal.subject,
        action="membership.delete",
        object_type="membership",
        object_id=membership_id,
        detail={},
    )
