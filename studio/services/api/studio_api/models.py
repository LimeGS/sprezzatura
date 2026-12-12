"""Durable Studio data model.

PostgreSQL is the production authority; SQLite is supported for local tests and
single-node development.  No scientific payload is stored in these tables: rows
hold identities, ACLs, receipts, locations and provenance.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base, PortableJSON


def uid() -> str:
    return str(uuid.uuid4())


def now() -> datetime:
    return datetime.now(timezone.utc)


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, onupdate=now)


class Project(Base, TimestampMixin):
    __tablename__ = "projects"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    slug: Mapped[str] = mapped_column(String(120), unique=True)
    name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str | None] = mapped_column(Text)
    created_by: Mapped[str] = mapped_column(String(200))

    memberships: Mapped[list["Membership"]] = relationship(back_populates="project")


class User(Base, TimestampMixin):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    subject: Mapped[str] = mapped_column(String(300), unique=True)
    email: Mapped[str | None] = mapped_column(String(300))
    display_name: Mapped[str | None] = mapped_column(String(200))
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False)


class Membership(Base, TimestampMixin):
    __tablename__ = "memberships"
    __table_args__ = (UniqueConstraint("project_id", "subject", name="uq_membership_project_subject"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    subject: Mapped[str] = mapped_column(String(300), index=True)
    role: Mapped[str] = mapped_column(String(20), default="viewer")
    project: Mapped[Project] = relationship(back_populates="memberships")


class StorageRoot(Base, TimestampMixin):
    __tablename__ = "storage_roots"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    name: Mapped[str] = mapped_column(String(120), unique=True)
    path: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(String(30), default="managed")
    managed: Mapped[bool] = mapped_column(Boolean, default=True)
    read_only: Mapped[bool] = mapped_column(Boolean, default=False)


class ImportRoot(Base, TimestampMixin):
    __tablename__ = "import_roots"
    __table_args__ = (UniqueConstraint("project_id", "path", name="uq_import_root_project_path"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    path: Mapped[str] = mapped_column(Text)
    created_by: Mapped[str] = mapped_column(String(300))


class Resource(Base, TimestampMixin):
    __tablename__ = "resources"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(300))
    kind: Mapped[str] = mapped_column(String(60), index=True)
    status: Mapped[str] = mapped_column(String(30), default="DRAFT", index=True)
    tags: Mapped[list] = mapped_column(PortableJSON, default=list)
    created_by: Mapped[str] = mapped_column(String(300))


class ResourceRevision(Base):
    __tablename__ = "resource_revisions"
    __table_args__ = (
        UniqueConstraint("resource_id", "revision_no", name="uq_revision_resource_number"),
        Index("ix_revision_resource_created", "resource_id", "created_at"),
    )
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    resource_id: Mapped[str] = mapped_column(ForeignKey("resources.id", ondelete="CASCADE"), index=True)
    revision_no: Mapped[int] = mapped_column(Integer)
    content_sha256: Mapped[str] = mapped_column(String(64), index=True)
    bytes: Mapped[int] = mapped_column(BigInteger, default=0)
    media_type: Mapped[str | None] = mapped_column(String(200))
    schema: Mapped[str | None] = mapped_column(String(200))
    scientific_meta: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    raw_receipt: Mapped[dict | None] = mapped_column(PortableJSON)
    created_by: Mapped[str] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class ResourceLocation(Base):
    __tablename__ = "resource_locations"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    revision_id: Mapped[str] = mapped_column(ForeignKey("resource_revisions.id", ondelete="CASCADE"), index=True)
    storage_root_id: Mapped[str | None] = mapped_column(ForeignKey("storage_roots.id", ondelete="SET NULL"))
    scheme: Mapped[str] = mapped_column(String(20), default="local")
    path: Mapped[str] = mapped_column(Text)
    size: Mapped[int] = mapped_column(BigInteger, default=0)
    mtime_ns: Mapped[int | None] = mapped_column(BigInteger)
    verified_sha256: Mapped[str | None] = mapped_column(String(64))
    is_managed: Mapped[bool] = mapped_column(Boolean, default=True)
    read_only: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class BundleMember(Base):
    __tablename__ = "bundle_members"
    __table_args__ = (UniqueConstraint("bundle_revision_id", "member_revision_id", name="uq_bundle_member"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    bundle_revision_id: Mapped[str] = mapped_column(ForeignKey("resource_revisions.id", ondelete="CASCADE"), index=True)
    member_revision_id: Mapped[str] = mapped_column(
        ForeignKey("resource_revisions.id", ondelete="RESTRICT"), index=True
    )
    role: Mapped[str] = mapped_column(String(60), default="member")
    relative_path: Mapped[str | None] = mapped_column(Text)
    sha256: Mapped[str | None] = mapped_column(String(64))


class GeometryRevision(Base):
    __tablename__ = "geometry_revisions"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    revision_id: Mapped[str] = mapped_column(
        ForeignKey("resource_revisions.id", ondelete="CASCADE"), unique=True, index=True
    )
    frame_id: Mapped[str] = mapped_column(String(64), index=True)
    shape_zyx: Mapped[list] = mapped_column(PortableJSON)
    origin_xyz_um: Mapped[list] = mapped_column(PortableJSON)
    spacing_xyz_um: Mapped[list] = mapped_column(PortableJSON)
    ct_pyramid_level: Mapped[int | None] = mapped_column(Integer)
    roi_zyx_half_open: Mapped[list | None] = mapped_column(PortableJSON)
    field_roi_nodes_zyx_half_open: Mapped[list | None] = mapped_column(PortableJSON)
    dtype: Mapped[str | None] = mapped_column(String(30))
    sentinel: Mapped[float | None] = mapped_column(Float)
    masks: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    support: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    sheet_step: Mapped[float | None] = mapped_column(Float)
    raw_field_units: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    checks: Mapped[dict] = mapped_column(PortableJSON, default=dict)


class LineageEdge(Base):
    __tablename__ = "lineage_edges"
    __table_args__ = (UniqueConstraint("parent_revision_id", "child_revision_id", "relation", name="uq_lineage"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    parent_revision_id: Mapped[str] = mapped_column(ForeignKey("resource_revisions.id", ondelete="CASCADE"), index=True)
    child_revision_id: Mapped[str] = mapped_column(ForeignKey("resource_revisions.id", ondelete="CASCADE"), index=True)
    relation: Mapped[str] = mapped_column(String(60))
    detail: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Verification(Base):
    __tablename__ = "verifications"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    revision_id: Mapped[str] = mapped_column(ForeignKey("resource_revisions.id", ondelete="CASCADE"), index=True)
    method: Mapped[str] = mapped_column(String(120))
    status: Mapped[str] = mapped_column(String(40))
    receipt_sha256: Mapped[str | None] = mapped_column(String(64))
    raw: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    created_by: Mapped[str] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Annotation(Base):
    __tablename__ = "annotations"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    revision_id: Mapped[str] = mapped_column(ForeignKey("resource_revisions.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(60))
    body: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    created_by: Mapped[str] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class UploadSession(Base, TimestampMixin):
    __tablename__ = "upload_sessions"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    filename: Mapped[str] = mapped_column(String(300))
    expected_bytes: Mapped[int] = mapped_column(BigInteger)
    expected_sha256: Mapped[str | None] = mapped_column(String(64))
    offset: Mapped[int] = mapped_column(BigInteger, default=0)
    state: Mapped[str] = mapped_column(String(30), default="OPEN", index=True)
    partial_path: Mapped[str] = mapped_column(Text)
    created_by: Mapped[str] = mapped_column(String(300))


class ImportJob(Base, TimestampMixin):
    __tablename__ = "import_jobs"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    state: Mapped[str] = mapped_column(String(30), default="QUEUED", index=True)
    source_kind: Mapped[str] = mapped_column(String(30))
    source_path: Mapped[str] = mapped_column(Text)
    request: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    resource_id: Mapped[str | None] = mapped_column(ForeignKey("resources.id", ondelete="SET NULL"))
    error: Mapped[str | None] = mapped_column(Text)
    created_by: Mapped[str] = mapped_column(String(300))


class StorageReservation(Base):
    __tablename__ = "storage_reservations"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    run_id: Mapped[str | None] = mapped_column(ForeignKey("runs.id", ondelete="SET NULL"), index=True)
    bytes: Mapped[int] = mapped_column(BigInteger)
    state: Mapped[str] = mapped_column(String(20), default="HELD", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    released_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Pin(Base):
    __tablename__ = "pins"
    __table_args__ = (UniqueConstraint("revision_id", "project_id", name="uq_pin_revision_project"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    revision_id: Mapped[str] = mapped_column(ForeignKey("resource_revisions.id", ondelete="CASCADE"), index=True)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    reason: Mapped[str | None] = mapped_column(Text)
    created_by: Mapped[str] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class CredentialRef(Base):
    __tablename__ = "credential_refs"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    project_id: Mapped[str | None] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(120))
    scheme: Mapped[str] = mapped_column(String(40))
    secret_ref: Mapped[str] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class RecipeRevision(Base):
    __tablename__ = "recipe_revisions"
    __table_args__ = (UniqueConstraint("project_id", "recipe_id", "revision", name="uq_recipe_revision"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    project_id: Mapped[str | None] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    recipe_id: Mapped[str] = mapped_column(String(160), index=True)
    revision: Mapped[int] = mapped_column(Integer, default=1)
    operation_id: Mapped[str] = mapped_column(String(100))
    parameters: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    digest: Mapped[str] = mapped_column(String(64), index=True)
    runtime_requirements: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    created_by: Mapped[str] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Plan(Base):
    __tablename__ = "plans"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    recipe_revision_id: Mapped[str] = mapped_column(ForeignKey("recipe_revisions.id", ondelete="CASCADE"))
    request_digest: Mapped[str] = mapped_column(String(64), index=True)
    payload: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    state: Mapped[str] = mapped_column(String(20), default="QUEUED", index=True)
    error: Mapped[str | None] = mapped_column(Text)
    worker_id: Mapped[str | None] = mapped_column(ForeignKey("workers.id", ondelete="SET NULL"))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_by: Mapped[str] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Run(Base, TimestampMixin):
    __tablename__ = "runs"
    __table_args__ = (
        UniqueConstraint("project_id", "name", name="uq_run_project_name"),
        Index("ix_run_project_state", "project_id", "state"),
    )
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    recipe_revision_id: Mapped[str | None] = mapped_column(ForeignKey("recipe_revisions.id", ondelete="SET NULL"))
    operation_id: Mapped[str] = mapped_column(String(100))
    request: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    frozen_request: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    workspace_rel: Mapped[str] = mapped_column(Text)
    state: Mapped[str] = mapped_column(String(30), default="QUEUED", index=True)
    execution_state: Mapped[str] = mapped_column(String(30), default="QUEUED")
    requested_goal: Mapped[str | None] = mapped_column(String(60))
    publication_state: Mapped[str] = mapped_column(String(30), default="PENDING")
    numerical_state: Mapped[str] = mapped_column(String(30), default="UNMEASURED")
    physical_review: Mapped[str] = mapped_column(String(30), default="UNVALIDATED")
    revision: Mapped[int] = mapped_column(Integer, default=1)
    stop_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    created_by: Mapped[str] = mapped_column(String(300))


class Attempt(Base):
    __tablename__ = "attempts"
    __table_args__ = (UniqueConstraint("run_id", "attempt_no", name="uq_attempt_number"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    attempt_no: Mapped[int] = mapped_column(Integer)
    action: Mapped[str] = mapped_column(String(40), default="start")
    state: Mapped[str] = mapped_column(String(30), default="QUEUED", index=True)
    worker_id: Mapped[str | None] = mapped_column(ForeignKey("workers.id", ondelete="SET NULL"))
    runtime_profile_id: Mapped[str | None] = mapped_column(ForeignKey("runtime_profiles.id", ondelete="SET NULL"))
    reservation_id: Mapped[str | None] = mapped_column(ForeignKey("storage_reservations.id", ondelete="SET NULL"))
    compiled: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    supervisor: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    process_identity: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    fencing_token: Mapped[str] = mapped_column(String(64), default=uid)
    log_stdout: Mapped[str | None] = mapped_column(Text)
    log_stderr: Mapped[str | None] = mapped_column(Text)
    observation: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    reason: Mapped[str | None] = mapped_column(Text)
    exit_code: Mapped[int | None] = mapped_column(Integer)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class ActionRequest(Base):
    __tablename__ = "action_requests"
    __table_args__ = (UniqueConstraint("run_id", "idempotency_key", name="uq_action_idempotency"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    action: Mapped[str] = mapped_column(String(40))
    expected_revision: Mapped[int] = mapped_column(Integer)
    idempotency_key: Mapped[str] = mapped_column(String(200))
    request_digest: Mapped[str] = mapped_column(String(64))
    state: Mapped[str] = mapped_column(String(30), default="QUEUED")
    request: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    result: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    created_by: Mapped[str] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Artifact(Base):
    __tablename__ = "artifacts"
    __table_args__ = (
        UniqueConstraint("run_id", "relative_path", "sha256", name="uq_artifact_publication"),
        Index("ix_artifact_project_kind", "project_id", "kind"),
    )
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    run_id: Mapped[str | None] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    resource_revision_id: Mapped[str | None] = mapped_column(ForeignKey("resource_revisions.id", ondelete="SET NULL"))
    attempt_id: Mapped[str | None] = mapped_column(ForeignKey("attempts.id", ondelete="SET NULL"))
    kind: Mapped[str] = mapped_column(String(60), index=True)
    relative_path: Mapped[str] = mapped_column(Text)
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    bytes: Mapped[int] = mapped_column(BigInteger, default=0)
    schema: Mapped[str | None] = mapped_column(String(200))
    verified: Mapped[bool] = mapped_column(Boolean, default=False)
    meta: Mapped[dict] = mapped_column("metadata", PortableJSON, default=dict)
    raw: Mapped[dict | None] = mapped_column(PortableJSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Event(Base):
    __tablename__ = "events"
    __table_args__ = (Index("ix_event_project_id", "project_id", "id"), Index("ix_event_run_id", "run_id", "id"))
    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    run_id: Mapped[str | None] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"))
    attempt_id: Mapped[str | None] = mapped_column(ForeignKey("attempts.id", ondelete="SET NULL"))
    type: Mapped[str] = mapped_column(String(80), index=True)
    payload: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class AuditEvent(Base):
    __tablename__ = "audit_events"
    __table_args__ = (Index("ix_audit_project_created", "project_id", "created_at"),)
    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True)
    project_id: Mapped[str | None] = mapped_column(ForeignKey("projects.id", ondelete="SET NULL"))
    actor: Mapped[str] = mapped_column(String(300))
    action: Mapped[str] = mapped_column(String(120))
    object_type: Mapped[str] = mapped_column(String(80))
    object_id: Mapped[str] = mapped_column(String(200))
    detail: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    correlation_id: Mapped[str] = mapped_column(String(64), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class IdempotencyRecord(Base):
    __tablename__ = "idempotency_records"
    __table_args__ = (UniqueConstraint("scope", "key", name="uq_idempotency_scope_key"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    scope: Mapped[str] = mapped_column(String(200))
    key: Mapped[str] = mapped_column(String(200))
    request_digest: Mapped[str] = mapped_column(String(64))
    response_code: Mapped[int] = mapped_column(Integer)
    response: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    resource_type: Mapped[str | None] = mapped_column(String(60))
    resource_id: Mapped[str | None] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Worker(Base, TimestampMixin):
    __tablename__ = "workers"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    name: Mapped[str] = mapped_column(String(160), unique=True)
    token_hash: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(30), default="ONLINE")
    hostname: Mapped[str | None] = mapped_column(String(200))
    capabilities: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    last_heartbeat: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class RuntimeProfile(Base, TimestampMixin):
    __tablename__ = "runtime_profiles"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    name: Mapped[str] = mapped_column(String(160), unique=True)
    kind: Mapped[str] = mapped_column(String(40), default="cpu")
    platform: Mapped[str] = mapped_column(String(40), default="linux")
    python_executable: Mapped[str | None] = mapped_column(Text)
    cli_executable: Mapped[str | None] = mapped_column(Text)
    cuda: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(30), default="UNQUALIFIED")
    capabilities: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    created_by: Mapped[str] = mapped_column(String(300), default="system")


class Experiment(Base, TimestampMixin):
    __tablename__ = "experiments"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    state: Mapped[str] = mapped_column(String(30), default="DRAFT")
    frozen_inputs: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    evaluation: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    plan: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    created_by: Mapped[str] = mapped_column(String(300))


class ExperimentTrial(Base):
    __tablename__ = "experiment_trials"
    __table_args__ = (UniqueConstraint("experiment_id", "index", name="uq_trial_index"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiments.id", ondelete="CASCADE"), index=True)
    run_id: Mapped[str | None] = mapped_column(ForeignKey("runs.id", ondelete="SET NULL"))
    index: Mapped[int] = mapped_column(Integer)
    parameters: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    state: Mapped[str] = mapped_column(String(30), default="PLANNED")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Evaluation(Base):
    __tablename__ = "evaluations"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    trial_id: Mapped[str] = mapped_column(ForeignKey("experiment_trials.id", ondelete="CASCADE"), index=True)
    method: Mapped[str] = mapped_column(String(120))
    result: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    created_by: Mapped[str] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Bookmark(Base):
    __tablename__ = "bookmarks"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    target_type: Mapped[str] = mapped_column(String(40))
    target_id: Mapped[str] = mapped_column(String(200))
    view: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    version: Mapped[int] = mapped_column(Integer, default=1)
    created_by: Mapped[str] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Archive(Base):
    __tablename__ = "archives"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    path: Mapped[str] = mapped_column(Text)
    sha256: Mapped[str] = mapped_column(String(64))
    bytes: Mapped[int] = mapped_column(BigInteger)
    created_by: Mapped[str] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class RestoreJob(Base, TimestampMixin):
    __tablename__ = "restore_jobs"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    archive_id: Mapped[str] = mapped_column(ForeignKey("archives.id", ondelete="CASCADE"))
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    state: Mapped[str] = mapped_column(String(30), default="QUEUED")
    request: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    result: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    created_by: Mapped[str] = mapped_column(String(300))


class ModelTool(Base):
    __tablename__ = "model_tools"
    __table_args__ = (UniqueConstraint("name", "version", name="uq_model_tool_version"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uid)
    name: Mapped[str] = mapped_column(String(160))
    kind: Mapped[str] = mapped_column(String(40))
    version: Mapped[str] = mapped_column(String(80))
    sha256: Mapped[str | None] = mapped_column(String(64))
    path: Mapped[str | None] = mapped_column(Text)
    trust: Mapped[str] = mapped_column(String(30), default="PINNED")
    status: Mapped[str] = mapped_column(String(30), default="AVAILABLE")
    capabilities: Mapped[dict] = mapped_column(PortableJSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
