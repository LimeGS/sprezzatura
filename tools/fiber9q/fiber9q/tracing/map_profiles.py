"""Subvoxel cross sections of presence fields on isolated human S1A runs.

The response widths describe model probabilities. No volume outside the
sparse centreline is assumed to be a reviewed negative or a true tube.
"""

import itertools
import struct
from pathlib import Path

import numpy as np
from fiber9.data import _validate
from scipy.spatial import cKDTree
from scipy.special import expit, logit

TEMPERATURES = (1.0, 0.75, 0.5, 0.35, 0.25)
_PITCH = 9.0
_GRID = np.arange(-16, 17) * 0.25
_MID = len(_GRID) // 2


def _read(row: dict, truth: Path):
    shape = row["shape"]
    if (
        (row["scroll"], row["split"], row["voxel_size_um"]) != ("s1a", "validation", 9)
        or len(shape) != 3
        or not all(type(n) is int and 2 <= n <= 512 for n in shape)
    ):
        raise ValueError("Expected S1A validation at 9 µm")
    n, count = row["counts"]["points"], row["counts"]["instances"]
    if not 0 < count <= n // 2 or truth.stat().st_size != 4 + 12 * (n + count):
        raise ValueError("Invalid native annotation size")
    raw = truth.read_bytes()
    if struct.unpack_from("<I", raw)[0] != count:
        raise ValueError("Invalid run count")
    points = np.empty((n, 3), np.float32)
    runs = np.empty(n, np.int32)
    parent = np.empty(n, np.int32)
    family = np.empty(n, np.uint8)
    off, start = 4, 0
    for run in range(1, count + 1):
        f, p, length = struct.unpack_from("<IiI", raw, off)
        off += 12
        stop = start + length
        if length < 2 or stop > n or f not in (1, 2, 255):
            raise ValueError("Invalid human run")
        points[start:stop] = np.frombuffer(raw, "<f4", 3 * length, off).reshape(-1, 3)[
            :, ::-1
        ]
        runs[start:stop], parent[start:stop], family[start:stop] = run, p, f
        off += 12 * length
        start = stop
    if start != n or off != len(raw):
        raise ValueError("Incomplete human runs")
    _validate(points, runs, family, parent, shape)
    return points.astype(float), runs, family


def _sections(row: dict, truth: Path):
    """Choose matched anchors without consulting predictions, including weak ones."""
    p, runs, family = _read(row, truth)
    # Four original samples on either side give a ~4 voxel tangent chord.
    edge = np.minimum(p, np.array(row["shape"]) - 1 - p).min(1)
    idx = (
        np.flatnonzero(
            (runs[:-8] == runs[8:]) & (family[4:-4] != 255) & (edge[4:-4] >= 4)
        )
        + 4
    )
    if len(idx) > 4096:
        idx = idx[(np.arange(4096) * len(idx)) // 4096]
    candidates = len(idx)
    chord = p[idx + 4] - p[idx - 4]
    straight = np.linalg.norm(chord, axis=1) >= 3
    idx = idx[straight]
    # Radius 4 for each ray, sqrt(3) for interpolation and at most 0.4
    # to an observed endpoint. Reject other runs, uncertain traces and
    # nonlocal parts of this run (over eight voxels of arc length away).
    nearby = cKDTree(p).query_ball_point(p[idx], 6.25)
    isolated = [
        j
        for j, ix in zip(idx, nearby, strict=True)
        if np.all((runs[ix] == runs[j]) & (np.abs(np.asarray(ix) - j) <= 16))
    ]
    i = np.array(isolated, dtype=np.intp)
    d = p[i + 4] - p[i - 4]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    # Canonical tangent sign. Signed offsets use a reproducible local
    # frame and do not define a global anatomical direction.
    d *= np.sign(d[np.arange(len(i)), np.argmax(abs(d), axis=1)])[:, None]
    seed = np.eye(3)[np.argmin(abs(d), axis=1)]
    a = seed - d * (seed * d).sum(1, keepdims=True)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(d, a)
    directions = np.stack(
        (a, (a + b) / np.sqrt(2.0), b, (b - a) / np.sqrt(2.0)), axis=1
    )
    locations = (
        p[i, None, None, :] + directions[:, :, None, :] * _GRID[None, None, :, None]
    )
    return locations.reshape(-1, len(_GRID), 3), np.repeat(family[i], 4), candidates


def _sample(maps: np.ndarray, locations: np.ndarray) -> np.ndarray:
    """Temper each grid probability before trilinear interpolation.

    Gather only contributing voxel corners. A dense 450³ float volume per
    temperature would increase the host memory and file traffic.
    """
    shape = np.asarray(maps.shape[1:])
    lo = np.clip(np.floor(locations).astype(np.int32), 0, shape - 2)
    w = np.clip(locations - lo, 0.0, 1.0)
    result = np.zeros((len(TEMPERATURES), *locations.shape[:2]))
    for corner in itertools.product((0, 1), repeat=3):
        coords = tuple((lo + corner).transpose(2, 0, 1))
        vh = maps[(slice(None), *coords)]
        p = vh[0] + vh[1]
        if not np.all((vh >= 0) & (vh <= 1)) or not np.all(p <= 1.00001):
            raise ValueError("Invalid response in profile")
        p = np.clip(p.astype(float), 0, 1)
        weight = np.where(corner, w, 1 - w).prod(2)
        result[0] += weight * p
        odds = logit(p)
        for i, t in enumerate(TEMPERATURES[1:], 1):
            result[i] += weight * expit(odds / t)
    return result


def _summary(y: np.ndarray) -> dict:
    """Measure the nearest two half-height crossings around a central maximum."""
    n = len(y)
    maximum = y.max(1)
    # Avoid splitting a saturated plateau on trilinear round-off.
    top = np.isclose(y, maximum[:, None], rtol=0.0, atol=1e-12)
    first = top.argmax(1)
    last = len(_GRID) - 1 - top[:, ::-1].argmax(1)
    offset = (_GRID[first] + _GRID[last]) / 2
    # A flat or disconnected maximum has no unique peak location.
    detected = (
        (maximum >= 0.5)
        & (np.abs(offset) <= 1.5)
        & (top.sum(1) == last - first + 1)
        & (last - first < len(_GRID) - 1)
    )
    cut = maximum / 2
    ix = np.arange(len(_GRID))
    below = y < cut[:, None]
    left = np.where(below & (ix < first[:, None]), ix, -1).max(1)
    right = np.where(below & (ix > last[:, None]), ix, len(_GRID)).min(1)
    valid = detected & (left >= 0) & (right < len(_GRID))

    def crossing(indices, step):
        i = indices[valid]
        values = y[valid, i]
        t = (cut[valid] - values) / (y[valid, i + step] - values)
        return _GRID[i] + 0.25 * t * step

    width = (crossing(right, -1) - crossing(left, 1)) * _PITCH
    radial = 0.5 * (y[:, : _MID + 1][:, ::-1] + y[:, _MID:])
    summary = {
        "support": n,
        "detected": int(detected.sum()),
        "undetected": int((~detected).sum()),
        "fwhm_valid": len(width),
        "fwhm_censored": int((detected & ~valid).sum()),
        "fwhm_um": float(np.median(width)) if len(width) else None,
        "peak_abs_um": float(np.median(abs(offset[detected])) * _PITCH)
        if detected.any()
        else None,
        "peak_signed_um": float(offset[detected].mean() * _PITCH)
        if detected.any()
        else None,
        "contrast": float((radial[:, 0] - radial[:, 12]).mean()) if n else None,
        "radii_um": (_GRID[_MID:] * _PITCH).tolist(),
        "mean_profile": radial.mean(0).tolist() if n else [None] * (_MID + 1),
    }
    # Shapes alone: report sensitivity to four hypothetical binary radii
    # across ALL sections, including absent and censored responses.
    for r, key in ((0.5, "0_5"), (1, "1"), (2, "2"), (3, "3")):
        target = np.abs(_GRID) <= r
        summary["tube_mae_r" + key] = float(np.abs(y - target).mean()) if n else None
    inner = np.abs(_GRID) <= 2
    gaussian = np.exp(-0.5 * (_GRID[inner] / 1.5) ** 2)
    summary["gaussian_mae_r2"] = (
        float(np.abs(y[:, inner] - gaussian).mean()) if n else None
    )
    return summary


def profiles(row: dict, truth: Path, maps: np.ndarray) -> list[dict]:
    """Report four diameters per anchor, by true family and pooled, in µm."""
    if maps.shape != (2, *row["shape"]) or maps.dtype.kind != "f":
        raise ValueError("Expected two floating point maps in ZYX order")
    locations, family, candidates = _sections(row, truth)
    y = _sample(maps, locations)
    return [
        {
            "temperature": t,
            "candidate_anchors": candidates,
            "retained_anchors": len(family) // 4,
            **_summary(values),
            "by_family": {
                "v": _summary(values[family == 1]),
                "h": _summary(values[family == 2]),
            },
        }
        for t, values in zip(TEMPERATURES, y, strict=True)
    ]
