"""E21 strict over arbitrary turn-slim native output rasters. XYZ are in um.

Compile with:
g++ -O3 -fno-math-errno -ffp-contract=off -std=c++20 -shared -fPIC audit.cpp -o native.so

An atlas NPZ has segments [first_row, first_col, vertical, cells] in
source grid coordinates. The two vertices at station k of a horizontal
chart are (y, x+k) and (y+1, x+k). For a vertical chart they are (y+k, x)
and (y+k, x+1). The diagonal always joins the lower-left to the upper-right.
Offsets address pairs of vertices in the concatenated array uv_um.
Each strict chart has an independent origin. No units across charts.
"""

import ctypes as C
import math
from pathlib import Path

import numpy as np

_lib = C.CDLL(str(Path(__file__).with_name("native.so")))
_int, _ptr = C.c_int, C.c_void_p
_lib.strips.argtypes = [_int] * 4 + [_ptr] * 8
_lib.strips.restype = _int
_lib.audited.argtypes = [_int] * 5 + [_ptr] * 2 + [C.c_double] + [_ptr] * 6
_lib.audited.restype = _int


def _args(*arrays):
    return [a.ctypes.data for a in arrays]


def _score(peak, squared, over, area_over, area_sq, n, area):
    return {
        "max_error": float(peak),
        "squared_error": float(squared),
        "over_limit": int(over),
        "rms_error": math.sqrt(squared / max(n, 1)),
        "area_over": float(area_over),
        "area_squared_error": float(area_sq),
        "area_rms_error": math.sqrt(area_sq / area) if area else 0.0,
        "passed": bool(n and over == 0 and peak <= 0.01),
    }


def aggregate(results):
    """Combine disjoint, already partitioned faces. Inter-extraction seams are excluded."""
    rows = list(results)
    keys = (
        "triangles",
        "charts",
        "broken_edges",
        "min_strips_before_collisions",
        "collision_splits",
        "extra_block_edges",
        "tiles",
        "cut_length_um",
        "area_um2",
    )
    out = {k: sum(t[k] for t in rows) for k in keys}
    for k in ("before", "after"):
        a = [t[k] for t in rows]
        out[k] = _score(
            max((x["max_error"] for x in a), default=0),
            *(
                sum(x[q] for x in a)
                for q in (
                    "squared_error",
                    "over_limit",
                    "area_over",
                    "area_squared_error",
                )
            ),
            out["triangles"],
            out["area_um2"],
        )
    return out


def _one(xyz, active, pitch, base, ct, save, compact):
    h, w = xyz.shape[:2]
    quad = np.full((h, w), -1, dtype="i4")
    n = int(active.sum())
    quad[:-1, :-1][active] = np.arange(n, dtype="i4")
    ids = np.arange(h * w, dtype="i4")
    idx = np.empty(4 * n, "i4")
    uv = np.empty((4 * n, 2), "f8")
    tri = np.empty((n, 6), "i4")
    chart = np.empty(2 * n, "i4")
    stats = np.empty(7, "f8")
    count = _lib.strips(w, h, n, 2, *_args(quad, ids, xyz, idx, uv, tri, chart, stats))
    if count < 1 or not np.isfinite(stats).all():
        raise ValueError(f"E21 strict failed ({count}) on {n} cells start row {base}")
    nc = int(stats[0])
    seg = np.zeros((nc, 4), "i4")
    r = np.empty(13, "f8")
    status = _lib.audited(
        w,
        h,
        n,
        nc,
        count,
        *_args(quad, xyz),
        pitch,
        *_args(idx, uv, tri, chart, seg, r),
    )
    if status != 0 or not np.isfinite(r).all():
        raise ValueError(f"E21 independent face/UV audit failed ({status})")
    if (
        r[11] != stats[3]
        or not math.isclose(r[10], stats[6], rel_tol=1e-9)
        or not math.isclose(r[12], stats[4], rel_tol=1e-9)
    ):
        raise ValueError("E21 seam or area mismatch")
    if r[5] > 0.01:
        raise ValueError("E21 strict error exceeds 1%")
    if save is not None:
        seg[:, 0] += base
        save["segments"].append(seg)
        if not compact:
            save["uv_um"].append(uv[:count].copy())
            if ct is not None:
                vals = np.asarray(ct).ravel()[idx[:count]]
                if not np.isfinite(vals).all():
                    raise ValueError("nonfinite CT at valid chart vertex")
                save["ct"].append(vals)
    return {
        "triangles": 2 * n,
        "charts": nc,
        "min_strips_before_collisions": int(stats[1]),
        "collision_splits": nc - int(stats[1]),
        "broken_edges": int(r[11]),
        "extra_block_edges": 0,
        "tiles": 1,
        "area_um2": float(r[10]),
        "cut_length_um": float(r[12]),
        "before": _score(*r[:5], 2 * n, r[10]),
        "after": _score(*r[5:10], 2 * n, r[10]),
    }


def process(
    xyz,
    mask,
    pitch_um=8.64,
    atlas_path=None,
    ct=None,
    max_sites=3000000,
    owned=None,
    compact=False,
):
    """Measure strict E21 and turn_metric on identical cells. No TS input resampling.

    max_sites bounds working memory. One row of vertices overlaps adjacent batches.
    'owned' can mask out cells owned by another extraction. If compact=True, keep
    segment descriptors only. Recreate UV from the same XYZ with the E21 solver.
    """
    xyz = np.asarray(xyz)
    mask = np.asarray(mask)
    if mask.ndim != 2 or xyz.shape != (*mask.shape, 3) or not 0 < pitch_um < np.inf:
        raise ValueError("XYZ or mask shape or pitch")
    h, w = mask.shape
    if h < 2 or w < 2 or not (2 * w <= max_sites <= 100_000_000):
        raise ValueError("grid too wide or small")
    if owned is not None and owned.shape != (h - 1, w - 1):
        raise ValueError("owned mask must address cells")
    if ct is not None and ct.shape != (h, w):
        raise ValueError("CT shape")
    rows = max_sites // w - 1
    cuts = 0
    cut_len = 0.0
    results = []
    last = None
    save = None if atlas_path is None else {"segments": [], "uv_um": [], "ct": []}
    for lo in range(0, h - 1, rows):
        end = min(h - 1, lo + rows)
        s = slice(lo, end + 1)
        m = mask[s] != 0
        active = m[1:, 1:] & m[:-1, 1:] & m[:-1, :-1] & m[1:, :-1]
        if owned is not None:
            active &= owned[lo:end] != 0
        if last is not None:
            i = np.flatnonzero(last & active[0])
            cuts += len(i)
            cut_len += float(
                np.linalg.norm(xyz[lo, i + 1].astype("f8") - xyz[lo, i], axis=1).sum()
            )
        last = active[-1].copy()
        if active.any():
            points = np.ascontiguousarray(xyz[s], dtype="f8")
            results.append(
                _one(
                    points,
                    active,
                    float(pitch_um),
                    lo,
                    None if ct is None else ct[s],
                    save,
                    compact,
                )
            )
    out = aggregate(results)
    out["broken_edges"] += cuts
    out["extra_block_edges"] += cuts
    out["cut_length_um"] += cut_len
    if save is not None and out["triangles"]:
        seg = np.concatenate(save["segments"])
        offs = np.r_[0, np.cumsum(2 * (seg[:, 3] + 1), dtype="i8")]
        data = {
            "segments": seg,
            "offsets": offs,
            "shape_yx": np.array([h, w]),
            "pitch_um": pitch_um,
        }
        if not compact:
            data["uv_um"] = np.concatenate(save["uv_um"])
            if ct is not None:
                data["ct"] = np.concatenate(save["ct"])
            if offs[-1] != len(data["uv_um"]):
                raise ValueError("bad offsets")
        with Path(atlas_path).open("wb") as f:
            np.savez(f, **data)
    return out
