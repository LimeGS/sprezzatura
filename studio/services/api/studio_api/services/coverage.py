"""Declared acquisition domains in native CT coordinates; sparse support is not coverage.

The geometry itself (CT frames, Lasagna crops, AFV coverage) is evaluated by the
science service in the CLI image; this module resolves revisions and keeps the
integer ROI algebra used by planning.
"""

from __future__ import annotations

import json
from importlib.resources import files

from sqlalchemy.orm import Session
from studio_contracts.coverage import (
    PUBLIC_ROOT,
)
from studio_contracts.coverage import (
    coverage_error as _coverage_error,
)
from studio_contracts.coverage import (
    intersection as _intersection,
)
from studio_contracts.coverage import (
    merge_regions as merge_regions,
)
from studio_contracts.coverage import (
    require as _require,
)

from ..models import Resource, ResourceRevision
from . import science
from .resources import resolve_revision_path


def contains_roi(regions: list, roi: list) -> bool:
    """Subtract the union from the requested box, without allocating a voxel mask."""
    if not isinstance(roi, list) or len(roi) != 6 or any(type(n) is not int for n in roi):
        return False
    if any(roi[i] < 0 or roi[i] >= roi[i + 1] for i in (0, 2, 4)):
        return False
    remaining = [roi]
    for region in regions:
        next_remaining = []
        for box in remaining:
            overlap = _intersection(box, region)
            if overlap is None:
                next_remaining.append(box)
                continue
            core = box[:]
            for i in (0, 2, 4):
                if core[i] < overlap[i]:
                    piece = core[:]
                    piece[i + 1] = overlap[i]
                    next_remaining.append(piece)
                    core[i] = overlap[i]
                if core[i + 1] > overlap[i + 1]:
                    piece = core[:]
                    piece[i] = overlap[i + 1]
                    next_remaining.append(piece)
                    core[i + 1] = overlap[i + 1]
        if len(next_remaining) > 2048:
            return False
        remaining = next_remaining
        if not remaining:
            return True
    return not remaining


def _public_source(parameters):
    catalog = json.loads(files("studio_api").joinpath("public_scans.json").read_text())
    selected = next(
        (s for s in catalog if s["scroll"] == parameters.get("scroll") and s["scan"] == parameters.get("scan")), None
    )
    _require(selected is not None, "Select a public CT from the Studio catalog.")
    return f"{PUBLIC_ROOT}{selected['scroll']}/volumes/{selected['volume']}"


def ct_frame(source: str, parameters: dict) -> dict:
    """Physical frame and identity of a CT source, computed in the CLI image."""
    return science.call("geometry.ct_frame", source=str(source), parameters=parameters)


def lasagna_boxes(path, ct: dict) -> list:
    """Declared Lasagna crops of a v2 manifest checked against ``ct``."""
    return science.call("geometry.lasagna_boxes", path=str(path), ct=ct)


def input_coverage(session: Session, project_id: str, parameters: dict, input_revisions: dict) -> dict:
    paths = {key: resolve_revision_path(session, project_id, revision) for key, revision in input_revisions.items()}
    source = None
    custom = [p for p in ("lasagna_input", "fibres") if p in paths or parameters.get(p)]
    if "field" not in paths and custom and "source" not in paths:
        try:
            source = _public_source(parameters)
        except ValueError as error:
            return {"status": "unknown", "regions": [], "inputs": [], "errors": [_coverage_error(error, "source")]}
    result = science.call(
        "coverage.compute",
        paths={key: str(value) for key, value in paths.items()},
        parameters=parameters,
        source=source,
    )
    for entry in result.get("inputs", []):
        revision = session.get(ResourceRevision, input_revisions[entry["parameter"]])
        resource = session.get(Resource, revision.resource_id)
        entry.update(revision_id=revision.id, name=resource.name)
    return result
