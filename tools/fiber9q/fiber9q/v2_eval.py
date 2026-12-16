"""Rank BF16 checkpoints on fixed S1A windows. All V1 metrics keep their units."""

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from . import geometry
from .data import COUNTS, KINDS

WEIGHTS = {
    "strict_family_harmonic": 0.40,
    "continuity": 0.25,
    "negative_rejection": 0.15,
    "orientation": 0.10,
    "subvoxel": 0.10,
}
# A single absent link must not dominate the ranking on a sparse fixture.
NEGATIVE_FLOOR = 32


def _macro(rows):
    result = {}
    for key in rows[0]:
        values = [r[key] for r in rows if r[key] is not None]
        result[key] = float(np.mean(values)) if values else None
    return result


def _check(windows):
    """Require complete 64³ validation for production-size runs."""
    full = COUNTS["validation"] * len(KINDS)
    if not windows or any(w["window"]["split"] != "validation" for w in windows):
        raise ValueError("expected validation windows only")
    side = windows[0]["ct"].shape[-1]
    if side > 64 or any(w["ct"].shape[-3:] != (side,) * 3 for w in windows):
        raise ValueError("inconsistent validation shape or side exceeds 64")
    if side < 64 and len(windows) < full:
        return False  # Small CPU fixtures have explicitly partial support.
    if side != 64 or len(windows) != full:
        raise ValueError(f"expected {full} validation windows at 64 cubed")
    groups = defaultdict(set)
    for batch in windows:
        meta = batch["window"]
        groups[meta["cube"]].add(meta["kind"])
    if len(groups) != COUNTS["validation"] or any(
        kinds != set(KINDS) for kinds in groups.values()
    ):
        raise ValueError("incomplete validation coverage")
    return True


def _add_negative_links(links, batch, prediction):
    """Group signed edge observations by physical anchor and directed channel."""
    meta = batch["window"]
    raw = prediction[0]  # geometry.truth already checked the logits.
    shape = raw.shape[1:]
    index, sign = geometry._edges(batch, shape)
    negative = index[sign < 0]
    points = np.stack(np.unravel_index(negative, (6, *shape)), axis=1)
    points[:, 1:] += np.asarray(meta["origin_zyx"])
    active = raw[10:].ravel()[negative] >= 0
    for point, hit in zip(points, active, strict=True):
        links[(meta["cube"], *point)].append(bool(hit))


def _rank(macro, links, full):
    """Missing evidence earns zero. Keep unknown background out of the score."""
    if full and any(
        macro[key] is None
        for key in (
            "v_qual_recall",
            "h_qual_recall",
            "continuity",
            "false_bridge_rate",
            "axial_deg",
            "offset_median_samples",
        )
    ):
        raise ValueError("missing validation evidence for ranking")
    v, h = macro["v_qual_recall"] or 0.0, macro["h_qual_recall"] or 0.0
    angle, shift = macro["axial_deg"], macro["offset_median_samples"]
    # Average the views of each negative link first. The denominator floor
    # limits the reward for rejections when only a few links have labels.
    rejections = sum(1 - float(np.mean(values)) for values in links.values())
    terms = {
        "strict_family_harmonic": 2 * v * h / (v + h) if v + h else 0.0,
        "continuity": macro["continuity"] or 0.0,
        "negative_rejection": rejections / max(NEGATIVE_FLOOR, len(links)),
        "orientation": 1 - angle / 90 if angle is not None else 0.0,
        "subvoxel": max(0.0, 1 - shift) if shift is not None else 0.0,
    }
    score = sum(WEIGHTS[k] * v for k, v in terms.items())
    if not np.isfinite(score):
        raise ValueError("nonfinite checkpoint score")
    return score, terms, 1 - rejections / len(links) if links else None


def _context(volume, window, side):
    """Keep exactly the original target lattice, including targets at a cube face."""
    width = window["patch"]
    pos = np.asarray(window["origin_zyx"])
    limit = np.asarray(volume.shape) - side
    if (
        width > side
        or np.any(limit < 0)
        or (pos < 0).any()
        or (pos + width > np.asarray(volume.shape)).any()
    ):
        raise ValueError("context exceeds a source cube")
    origin = np.clip(pos - (side - width) // 2, 0, limit)
    block = tuple(map(slice, origin, origin + side))
    x = np.array(volume[block], dtype=np.float32, order="C")
    mean, std = x.mean(), x.std()
    x -= mean
    x /= max(std, 10.0)
    crop = tuple(map(slice, pos - origin, pos - origin + width))
    return torch.from_numpy(x)[None, None], crop, origin.tolist()


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module, windows: Sequence[dict], *, context=None
) -> dict[str, Any]:
    """Stream validation predictions and preserve each module's original mode."""
    full = _check(windows)
    device = next(model.parameters()).device
    volumes = {}
    context_origins = []
    if context is not None:
        cohort, side = context
        for row in cohort.splits["validation"]:
            volumes[row["id"]] = np.load(
                cohort.manifest.parent / row["ct"], mmap_mode="r", allow_pickle=False
            )
    rows = []
    cubes = defaultdict(list)
    links = defaultdict(list)
    zero = []
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        for batch in windows:
            if context is None:
                x, crop = batch["ct"], ()
            else:
                key = batch["window"]["cube"]
                x, crop, origin = _context(volumes[key], batch["window"], side)
                context_origins.append(origin)
            prediction = (
                model(x.to(device))[(Ellipsis, *crop)]
                .float()
                .cpu()
                .contiguous()
                .numpy()
            )
            row = geometry.truth(prediction, batch)
            rows.append(row)
            cubes[batch["window"]["cube"]].append(row)
            _add_negative_links(links, batch, prediction)
            if row["offsets"]:
                mask = geometry._array(batch["offset_valid"])[0].astype(bool)
                target = geometry._array(batch["offset"])[0, :, mask]
                zero.append(float(np.median(np.linalg.norm(target, axis=1))))
            del prediction
    finally:
        for module, mode in modes:
            module.training = mode

    macro = _macro(rows)
    score, terms, rate = _rank(macro, links, full)
    return {
        "input_side": windows[0]["ct"].shape[-1] if context is None else side,
        "context_origins_zyx": context_origins,
        "windows": rows,
        "window_ids": [dict(w["window"]) for w in windows],
        "macro": macro,
        "by_cube": {key: _macro(group) for key, group in cubes.items()},
        "zero_offset_median_samples": float(np.mean(zero)) if zero else None,
        "support": {
            "negative_windows": sum(r["negative_links"] > 0 for r in rows),
            "negative_links": sum(r["negative_links"] for r in rows),
            "distinct_negative_links": len(links),
            "false_bridge_rate_distinct": rate,
            "positive_links": sum(r["positive_links"] for r in rows),
            "reviewed_voxels": sum(r["reviewed_voxels"] for r in rows),
        },
        "terms": terms,
        "weights": dict(WEIGHTS),
        "negative_floor": NEGATIVE_FLOOR,
        "score": score,
    }
