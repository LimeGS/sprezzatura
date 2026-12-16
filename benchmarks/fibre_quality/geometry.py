"""Reference-free geometry of a trace set: length distribution and sharp turns.

The turn audit follows the hyper-fibre suspect-turn check (Hindsight coding-agent::fibre-rust,
"Completed reversible local AFV cleanup"): a point is suspect when the directions over the
69.12 µm before and after it differ by more than 60 degrees.
"""

from __future__ import annotations

import numpy as np

from .curves import Curve, resample


def lengths(curves: list[Curve], voxel_um: float) -> dict:
    mm = np.sort(np.array([c.length() for c in curves]) * voxel_um / 1000.0)[::-1]
    total = float(mm.sum())
    n50 = float(mm[np.searchsorted(np.cumsum(mm), total / 2)]) if total else 0.0
    return {
        "curves": len(curves),
        "total_length_mm": total,
        "n50_mm": n50,
        "median_length_mm": float(np.median(mm)) if len(mm) else 0.0,
        "curves_at_least_1mm": int((mm >= 1.0).sum()),
        "length_in_curves_at_least_1mm_share": float(mm[mm >= 1.0].sum() / total)
        if total
        else 0.0,
    }


def sharp_turns(
    curves: list[Curve], voxel_um: float, flank_um=69.12, angle_deg=60.0
) -> dict:
    flank = flank_um / voxel_um
    cos_max = np.cos(np.radians(angle_deg))
    events, scored = 0, 0.0
    for c in curves:
        xyz, arc = resample(c.xyz, 1.0)
        if arc[-1] < 2 * flank:
            continue
        i = np.arange(len(arc))
        a = np.searchsorted(arc, arc - flank)
        b = np.minimum(np.searchsorted(arc, arc + flank), len(arc) - 1)
        inside = (arc - flank >= 0) & (arc + flank <= arc[-1])
        v1 = xyz[i] - xyz[a]
        v2 = xyz[b] - xyz[i]
        cosang = np.einsum("ij,ij->i", v1, v2) / np.maximum(
            np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1), 1e-12
        )
        flag = inside & (cosang < cos_max)
        events += int(np.sum(np.diff(np.r_[0, flag.astype(int)]) == 1))
        scored += float(arc[-1] - 2 * flank)
    metres = scored * voxel_um / 1e6
    return {
        "sharp_turns": events,
        "sharp_turns_per_m": events / metres if metres else None,
    }
