"""Public CT scans used by runs, kept visible as metadata-only remote assets.

Selecting a public scan never registered anything, so Assets had no CT entries.
Registration records the catalogued S3 URL only; nothing is downloaded or copied.
"""

from __future__ import annotations

import json
from importlib.resources import files

from sqlalchemy import select
from sqlalchemy.orm import Session
from studio_contracts.digests import digest

from ..models import Resource, ResourceLocation, ResourceRevision, Run

PUBLIC_ROOT = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"


def catalog_scan(parameters: dict) -> dict | None:
    scroll, scan = parameters.get("scroll"), parameters.get("scan")
    if not scroll or not scan:
        return None
    catalog = json.loads(files("studio_api").joinpath("public_scans.json").read_text())
    return next((item for item in catalog if item["scroll"] == scroll and item["scan"] == scan), None)


def register(session: Session, project_id: str, actor: str, scan: dict) -> Resource | None:
    url = f"{PUBLIC_ROOT}{scan['scroll']}/volumes/{scan['volume']}"
    known = session.scalar(
        select(ResourceLocation.id)
        .join(ResourceRevision, ResourceLocation.revision_id == ResourceRevision.id)
        .join(Resource, ResourceRevision.resource_id == Resource.id)
        .where(Resource.project_id == project_id, ResourceLocation.path == url)
    )
    if known:
        return None
    resource = Resource(
        project_id=project_id,
        name=f"CT {scan['scroll']} {scan['scan']}",
        kind="ct",
        status="AVAILABLE",
        tags=["public-scan", scan["scroll"], scan["scan"]],
        created_by=actor,
    )
    session.add(resource)
    session.flush()
    revision = ResourceRevision(
        resource_id=resource.id,
        revision_no=1,
        content_sha256=digest({"remote": url}),
        bytes=0,
        media_type="application/x-zarr",
        scientific_meta={
            "resource_kind": "ct",
            "verification_scope": "REMOTE_UNVERIFIED",
            "metadata_verified": True,
            "payload_verified": False,
            "inspection": {"kind": "ct", "public_scan": scan, "source_url": url},
        },
        created_by=actor,
    )
    session.add(revision)
    session.flush()
    session.add(
        ResourceLocation(revision_id=revision.id, scheme="remote", path=url, size=0, is_managed=False, read_only=True)
    )
    session.flush()
    return resource


def register_for_parameters(session: Session, project_id: str, actor: str, parameters: dict | None) -> Resource | None:
    scan = catalog_scan(parameters or {})
    return register(session, project_id, actor, scan) if scan else None


def backfill(session: Session, project_id: str | None = None) -> int:
    """Register catalogued CTs already referenced by saved runs."""
    statement = select(Run)
    if project_id:
        statement = statement.where(Run.project_id == project_id)
    registered = 0
    for run in session.scalars(statement):
        parameters = run.frozen_request or (run.request or {}).get("parameters") or {}
        if register_for_parameters(session, run.project_id, run.created_by, parameters):
            registered += 1
    return registered


if __name__ == "__main__":  # deployment backfill: python -m studio_api.services.public_ct
    from studio_api.db import session_scope

    with session_scope() as session:
        print(json.dumps({"registered": backfill(session)}))
