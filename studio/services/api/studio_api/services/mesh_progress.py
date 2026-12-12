"""Read-only mesh-extraction progress: work advances by tiles, not by mesh."""

from __future__ import annotations

import math

from .field_progress import integer, sample


def _step(request):
    geometry = ((request or {}).get("parameters") or {}).get("geometry")
    value = geometry.get("sheet_step") if isinstance(geometry, dict) else None
    return value if type(value) in (int, float) and math.isfinite(value) and value > 0 else None


def _requested(request):
    levels = ((request or {}).get("parameters") or {}).get("levels")
    if not isinstance(levels, list):
        return []
    return [value for value in levels[:4096] if type(value) in (int, float) and math.isfinite(value)]


def _levels(receipt):
    rows = receipt.get("levels")
    if not isinstance(rows, list) or len(rows) > 4096:
        return None
    result = []
    for row in rows:
        if not isinstance(row, dict) or type(row.get("level")) not in (int, float):
            continue
        faces = integer(row.get("faces"))
        result.append(
            dict(
                level=row["level"],
                faces=faces,
                vertices=integer(row.get("vertices")),
                components=integer(row.get("components")),
                empty=faces == 0,
            )
        )
    return result


def project(reader, run, attempt, *, now, sample_key=None):
    """Status counters are the tile cursor; completion is only the MESH.json receipt."""
    request = getattr(run, "request", None) if isinstance(getattr(run, "request", None), dict) else {}
    if not isinstance(request.get("parameters"), dict):
        request = run.frozen_request or {}
    step = _step(request)
    requested = _requested(request)
    status = reader.read("STATUS.json")
    receipt = reader.read("MESH.json")
    total = integer(status.get("total_tiles"))
    done = integer(status.get("next_tile"))
    finished = receipt.get("status") == "MESH_READY"
    state = status.get("status")
    if finished:
        phase, done = "Finished", total if total is not None else done
    elif state == "CHECKPOINTED_STOP":
        phase = "Stopped"
    elif state == "EXTRACTING":
        phase = "Publishing mesh files" if total is not None and done == total else "Extracting tiles"
    else:
        phase = "Starting"
    active = bool(attempt and attempt.state == "RUNNING" and phase == "Extracting tiles")
    rate, eta, advanced = sample(sample_key, phase, done, total, now, active)
    return dict(
        phase=phase,
        unit="tiles",
        completed=done,
        total=total,
        rate_per_second=rate,
        eta_seconds=eta,
        last_progress_at=advanced,
        finished=finished,
        sheet_step=step,
        requested=[dict(phi=value, w=value / step if step else None) for value in requested],
        levels=_levels(receipt) if finished else None,
    )
