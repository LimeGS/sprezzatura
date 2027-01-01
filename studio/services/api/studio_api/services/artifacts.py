"""Artifact publication ledger and safe artifact rendering."""

from __future__ import annotations

import io
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session
from studio_adapters.base import Observation
from studio_contracts import zarr2
from studio_contracts.digests import digest

from ..errors import ApiError
from ..models import Artifact, Attempt, Resource, ResourceLocation, ResourceRevision, Run
from ..settings import settings
from ..storage import secure_join
from .paths import MODULE_OPERATIONS, mesh_output_path

RENDERABLE_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}
MAX_RENDER_BYTES = 64 << 20


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def record_observation(
    session: Session,
    *,
    run: Run,
    attempt: Attempt,
    observation: Observation,
    exit_code: int | None = None,
) -> dict:
    attempt.observation = {
        "execution_state": observation.execution_state,
        "requested_goal": observation.requested_goal,
        "publication_state": observation.publication_state,
        "numerical_state": observation.numerical_state,
        "physical_review": observation.physical_review,
        "progress": observation.progress,
        "reason": observation.reason,
        "receipts": observation.receipts,
        "observed_at": _utcnow().isoformat(),
    }
    run.execution_state = observation.execution_state
    run.publication_state = observation.publication_state
    run.numerical_state = observation.numerical_state
    run.physical_review = observation.physical_review
    if observation.requested_goal:
        run.requested_goal = observation.requested_goal
    run.state = _run_state(observation, exit_code)

    created = 0
    for publication in observation.publications:
        existing = session.scalar(
            select(Artifact).where(
                Artifact.run_id == run.id,
                Artifact.relative_path == publication.relative_path,
                Artifact.sha256 == publication.sha256,
            )
        )
        if existing is not None:
            existing.verified = publication.verified
            existing.kind = publication.kind
            existing.bytes = publication.bytes
            existing.meta = {
                **(existing.meta or {}),
                "publication_state": observation.publication_state,
                "observed_at": _utcnow().isoformat(),
            }
            continue
        artifact = Artifact(
            project_id=run.project_id,
            run_id=run.id,
            attempt_id=attempt.id,
            kind=publication.kind,
            relative_path=publication.relative_path,
            sha256=publication.sha256,
            bytes=publication.bytes,
            schema=publication.schema,
            verified=publication.verified,
            meta={
                "reason": publication.reason,
                "publication_state": observation.publication_state,
                "raw_interpretation": publication.raw_interpretation,
                **(
                    {"output_path": str(mesh_output_path(run, (attempt.compiled or {}).get("output_path")))}
                    if run.operation_id in MODULE_OPERATIONS
                    else {}
                ),
            },
            raw=publication.raw_interpretation,
        )
        session.add(artifact)
        created += 1
    session.flush()
    return {"created": created, "state": run.state}


def _run_state(observation: Observation, exit_code: int | None) -> str:
    mapping = {
        "COMPLETE": "COMPLETED",
        "COMPLETED": "COMPLETED",
        "FAILED": "FAILED",
        "PARTIAL": "PARTIAL",
        "PAUSED": "PAUSED",
        "BLOCKED": "BLOCKED",
        "STOPPED": "STOPPED",
        "CANCELLED": "CANCELLED",
        "RUNNING": "RUNNING",
    }
    # A status-only legacy receipt can explain the process exit but cannot
    # prove that a product was published.
    if observation.execution_state in {"COMPLETE", "COMPLETED"} and observation.publication_state == "UNVERIFIED":
        return "EXITED_NO_RECEIPT"
    if observation.execution_state in mapping:
        return mapping[observation.execution_state]
    if observation.execution_state == "EXITED":
        if exit_code == 0 and observation.publication_state == "PUBLISHED":
            return "COMPLETED"
        return "EXITED_NO_RECEIPT"
    return observation.execution_state


def publish_run_bundle(session: Session, run: Run, attempt: Attempt) -> Resource | None:
    selection = select(Artifact).where(Artifact.run_id == run.id, Artifact.verified.is_(True))
    if run.operation_id in MODULE_OPERATIONS:
        selection = selection.where(Artifact.attempt_id == attempt.id)
    artifacts = list(session.scalars(selection))
    if not artifacts:
        return None
    existing = session.scalar(
        select(Resource).where(
            Resource.project_id == run.project_id,
            Resource.name == f"{run.name} · run bundle",
        )
    )
    if existing is not None:
        return existing
    output = mesh_output_path(run, (attempt.compiled or {}).get("output_path"))
    size = sum(item.bytes for item in artifacts)
    identity = digest(sorted((item.relative_path, item.sha256) for item in artifacts))
    resource = Resource(
        project_id=run.project_id,
        name=f"{run.name} · run bundle",
        kind="run_bundle",
        status="AVAILABLE",
        tags=["run-output", run.operation_id.removeprefix("wf.")],
        created_by=run.created_by,
    )
    session.add(resource)
    session.flush()
    revision = ResourceRevision(
        resource_id=resource.id,
        revision_no=1,
        content_sha256=identity,
        bytes=size,
        media_type="application/vnd.winding-field.run-bundle",
        schema="studio.run-bundle/v1",
        scientific_meta={
            "resource_kind": "run_bundle",
            "run_id": run.id,
            "operation_id": run.operation_id,
            "execution_state": run.execution_state,
            "publication_state": run.publication_state,
            "numerical_state": run.numerical_state,
            "physical_review": run.physical_review,
            "verification_scope": "RECEIPTS_VERIFIED",
            "members": [{"path": item.relative_path, "sha256": item.sha256, "kind": item.kind} for item in artifacts],
            "notice": "Receipt-level bundle; not a full NTFS scan snapshot.",
        },
        created_by=run.created_by,
    )
    session.add(revision)
    session.flush()
    session.add(
        ResourceLocation(
            revision_id=revision.id,
            scheme="workspace",
            path=str(output),
            size=size,
            verified_sha256=None,
            is_managed=True,
            read_only=True,
        )
    )
    for artifact in artifacts:
        artifact.resource_revision_id = revision.id
    session.flush()
    return resource


def artifact_path(artifact: Artifact, run: Run, *, allow_directory: bool = False) -> Path:
    relative = artifact.relative_path
    if not relative:
        raise ApiError(404, "ARTIFACT_MISSING", "artifact has no recorded path")
    root = mesh_output_path(run, (artifact.meta or {}).get("output_path"))
    path = secure_join(root, relative, must_exist=True)
    if not (path.is_file() or (allow_directory and path.is_dir())):
        raise ApiError(409, "ARTIFACT_NOT_A_FILE", "the artifact is not a regular file")
    return path


def _artifact_dict(artifact: Artifact, *, run_name: str | None) -> dict:
    return {
        "id": artifact.id,
        "project_id": artifact.project_id,
        "run_id": artifact.run_id,
        "run_name": run_name,
        "kind": artifact.kind,
        "relative_path": artifact.relative_path,
        "sha256": artifact.sha256,
        "bytes": artifact.bytes,
        "schema": artifact.schema,
        "verified": artifact.verified,
        "metadata": artifact.meta,
        "raw_preserved": artifact.raw is not None,
        "created_at": artifact.created_at.isoformat(),
    }


def artifact_page(session: Session, artifacts: Sequence[Artifact]) -> list[dict]:
    if not artifacts:
        return []
    run_ids = list(dict.fromkeys(artifact.run_id for artifact in artifacts if artifact.run_id))
    run_names: dict[str, str] = {}
    if run_ids:
        run_names = {
            run_id: name for run_id, name in session.execute(select(Run.id, Run.name).where(Run.id.in_(run_ids)))
        }
    return [
        _artifact_dict(artifact, run_name=run_names.get(artifact.run_id) if artifact.run_id else None)
        for artifact in artifacts
    ]


def artifact_dict(session: Session, artifact: Artifact) -> dict:
    return artifact_page(session, [artifact])[0]


def render_artifact(artifact: Artifact, run: Run) -> tuple[bytes, str]:
    path = artifact_path(artifact, run)
    if path.stat().st_size > MAX_RENDER_BYTES:
        raise ApiError(413, "ARTIFACT_TOO_LARGE", "artifact exceeds the render budget")
    suffix = path.suffix.lower()
    if suffix not in RENDERABLE_IMAGE_SUFFIXES:
        raise ApiError(415, "NOT_RENDERABLE", "only raster images can be rendered in the authenticated origin")
    from PIL import Image

    with Image.open(path) as image:
        image.load()
        if image.mode not in {"RGB", "RGBA", "L"}:
            image = image.convert("RGB")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
    return buffer.getvalue(), "image/png"


def _validate_zarr_level(level: str) -> None:
    if (
        not level
        or "\x00" in level
        or "/" in level
        or "\\" in level
        or level in {".", ".."}
        or Path(level).name != level
    ):
        raise ApiError(422, "UNSAFE_PATH", "invalid Zarr level", field_path="level")


def array_info(path: Path, *, level: str = "0") -> dict:
    """Bounded Zarr metadata for the explorer; never reads chunk payloads."""

    _validate_zarr_level(level)
    if not path.is_dir():
        raise ApiError(422, "NOT_A_ZARR_STORE", "array metadata requires a Zarr directory store")
    try:
        level_path = secure_join(path, level, must_exist=True)
    except ApiError as error:
        if error.code == "NOT_FOUND":
            raise ApiError(422, "NOT_A_ZARR_STORE", f"cannot read Zarr level {level}") from error
        raise
    try:
        meta = zarr2.read_meta(level_path)
        levels = zarr2.levels(path)
    except (zarr2.ZarrError, OSError, KeyError, ValueError) as error:
        raise ApiError(422, "NOT_A_ZARR_STORE", f"cannot read Zarr level {level}") from error
    return {
        "level": level,
        "levels": levels,
        "shape_zyx": list(meta.shape),
        "chunks_zyx": list(meta.chunks),
        "dtype": meta.dtype,
    }


def preview_tile(
    path: Path,
    *,
    level: str,
    plane: str,
    index: int,
    window: tuple[int, int, int, int],
    vmin: float | None = None,
    vmax: float | None = None,
) -> bytes:
    """Ask the isolated preview pool for one tile; never render in the API."""

    config = settings()
    try:
        response = httpx.post(
            config.preview_url.rstrip("/") + "/tile",
            json={
                "path": str(path),
                "level": level,
                "plane": plane,
                "index": index,
                "window": list(window),
                "vmin": vmin,
                "vmax": vmax,
            },
            headers={"X-Preview-Token": config.preview_token},
            # This private RPC carries the preview token and managed file path.
            # Use the same direct service connection as the /science client.
            trust_env=False,
            timeout=30.0,
        )
    except httpx.HTTPError as error:
        raise ApiError(503, "PREVIEW_UNAVAILABLE", "the preview pool is unavailable") from error
    if response.status_code in {401, 403}:
        raise ApiError(503, "PREVIEW_UNAVAILABLE", "the preview pool rejected the API credentials")
    if response.status_code != 200:
        detail = "preview failed"
        try:
            detail = response.json().get("detail") or detail
        except ValueError:
            pass
        raise ApiError(response.status_code if response.status_code >= 400 else 502, "PREVIEW_FAILED", detail)
    return response.content
