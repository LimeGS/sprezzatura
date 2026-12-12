"""Declared acquisition domains in native CT coordinates; sparse support is not coverage.

The geometry itself (CT frames, Lasagna crops, AFV coverage) is evaluated by the
science service in the CLI image; this module resolves revisions and keeps the
integer ROI algebra used by planning.
"""

from __future__ import annotations

import json
from importlib.resources import files

from sqlalchemy.orm import Session

from ..models import Resource, ResourceRevision
from . import science
from .resources import resolve_revision_path

PUBLIC_ROOT = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
MAX_REGIONS = 128


def _coverage_error(error, parameter):
    message = (
        str(error)
        if isinstance(error, ValueError)
        else "Cannot resolve input coverage; check acquisition metadata and CT availability."
    )
    return {"code": "COVERAGE_UNKNOWN", "message": message, "field_path": parameter}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _intersection(a, b):
    box = [n for i in range(3) for n in (max(a[2 * i], b[2 * i]), min(a[2 * i + 1], b[2 * i + 1]))]
    return box if all(box[i] < box[i + 1] for i in (0, 2, 4)) else None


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


def merge_regions(regions: list) -> list:
    regions = sorted({tuple(box) for box in regions})
    previous = None
    while previous != regions:
        previous = regions[:]
        for axis in (0, 2, 4):
            merged = []
            for box in sorted(regions, key=lambda b: (b[:axis] + b[axis + 2 :], b[axis])):
                if (
                    merged
                    and merged[-1][:axis] + merged[-1][axis + 2 :] == box[:axis] + box[axis + 2 :]
                    and box[axis] <= merged[-1][axis + 1]
                ):
                    last = list(merged.pop())
                    last[axis + 1] = max(last[axis + 1], box[axis + 1])
                    merged.append(tuple(last))
                else:
                    merged.append(box)
            regions = sorted(merged)
    return [list(box) for box in regions]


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
