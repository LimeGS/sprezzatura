"""Frozen CT rising-edge audit of persisted proposals. No fitting or solve imports."""

import argparse
import json
import mmap
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

T = np.arange(-8, 8.125, 0.25, dtype="f4")
REASONS = ("common", "incomplete", "weak", "too_far", "ambiguous")


def detect(p):
    """Subvoxel maximum of dI/d(+W) on a line fixed at the original point."""
    g = gaussian_filter1d(p.astype(float), 0.8 / 0.25, order=1, axis=1) / 0.25
    peaks = (g > np.roll(g, 1, 1)) & (g >= np.roll(g, -1, 1)) & (np.abs(T) <= 4.5)
    j = np.where(peaks, g, -np.inf).argmax(1)
    i = np.arange(len(g))
    a, b, c = g[i, j - 1], g[i, j], g[i, j + 1]
    dx = np.divide(
        0.5 * (a - c), a + c - 2 * b, out=np.zeros_like(a), where=(a + c < 2 * b)
    )
    edge = T[j] + 0.25 * dx
    rivals = (peaks & (np.abs(T - T[j, None]) >= 1.5) & (g >= 0.75 * b[:, None])).any(1)
    why = np.select(
        [~np.isfinite(p).all(1), ~peaks.any(1) | (b < 10), np.abs(edge) > 3.5, rivals],
        [1, 2, 3, 4],
        default=0,
    )
    return edge, why


def match(row, col, moved, intensity):
    """Without replacement, match UV neighborhood and original CT level only."""
    width = int(col.max()) + 100
    codes = row.astype("i8") * width + col
    order = np.argsort(codes)
    sorted_codes = codes[order]
    taken = moved.copy()
    selected = []
    for idx in np.flatnonzero(moved):
        for radius in (4, 10, 24, 48):
            y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1].reshape(2, -1)
            keys = codes[idx] + y * width + x
            j = order[np.searchsorted(sorted_codes, keys).clip(max=len(order) - 1)]
            ok = (codes[j] == keys) & ~taken[j]
            if ok.any():
                cost = x * x + y * y + ((intensity[j] - intensity[idx]) / 10.0) ** 2
                best = j[np.argmin(np.where(ok, cost, np.inf))]
                selected.append(best)
                taken[best] = True
                break
        else:
            raise ValueError("no stationary control in a 48 pixel neighborhood")
    return np.asarray(selected, dtype="i8")


def score(edge, why, shift):
    ok = why == 0
    result = {
        "n": len(ok),
        **{reason: int((why == k).sum()) for k, reason in enumerate(REASONS)},
    }
    if not ok.any():
        return result
    a, b = edge[ok], (edge - shift)[ok]
    for name, v in [("before", a), ("after", b)]:
        result[name] = {
            "mae": float(abs(v).mean()),
            "rms": float(np.sqrt(np.mean(v * v))),
            "p50": float(np.median(abs(v))),
            "p95": float(np.percentile(abs(v), 95)),
            "signed_mean": float(v.mean()),
            "within_half_voxel": int((abs(v) <= 0.5).sum()),
        }
    result["improved"] = int((abs(b) < abs(a)).sum())
    result["worsened"] = int((abs(b) > abs(a)).sum())
    return result


def run(ct, origin, source):
    with np.load(source) as data:
        old, new, normals, row, col, level = [
            data[k] for k in ("old_xyz", "new_xyz", "normals", "row", "col", "before")
        ]
    moved = (new != old).any(1)
    m = np.flatnonzero(moved)
    controls = match(row, col, moved, level)
    out = {
        "anchors": len(old),
        "mean_uv_distance": float(
            np.hypot(row[m] - row[controls], col[m] - col[controls]).mean()
        ),
        "mean_level_difference": float(abs(level[m] - level[controls]).mean()),
    }
    raw = {}
    for name, idx in [("moved", m), ("stationary", controls)]:
        n = normals[idx].astype(float)
        length = np.linalg.norm(n, axis=1)
        n /= np.where(length > 1e-6, length, np.nan)[:, None]
        delta = new[idx].astype(float) - old[idx]
        shift = (delta * n).sum(1)
        samples = []
        for i in range(0, len(idx), 96):
            s = slice(i, i + 96)
            xyz = old[idx[s], None, :] - origin + n[s, None, :] * T[None, :, None]
            profiles = map_coordinates(
                ct,
                np.moveaxis(xyz[..., ::-1], -1, 0),
                order=1,
                output=np.float32,
                mode="constant",
                cval=np.nan,
                prefilter=False,
            )
            samples.append(profiles)
            ct._mmap.madvise(mmap.MADV_DONTNEED)
        e, why = detect(np.concatenate(samples))
        raw[name] = e, why, shift
        out[name] = score(e, why, shift)
        out[name]["max_tangential_vox"] = float(
            np.nanmax(np.linalg.norm(delta - shift[:, None] * n, axis=1))
        )
    return out, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "solutions", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    frame = json.loads((args.inputs / "frame.json").read_text())
    ct = np.load(args.inputs / "ct.npy", mmap_mode="r")
    out = {
        "voxel_um": frame["voxel_um"],
        "units": "CT voxels",
        "method": "Frozen old-XYZ line, +W rising derivative sigma 0.8, step 0.25. Exclude incomplete, peak <10 gray/voxel, distance >3.5, or rival >=75% at >=1.5 within +/-4.5. No independent anatomical labels.",
    }
    pool = []
    for k in [90, 91]:
        out[str(k)], raw = run(
            ct, np.array(frame["ct_origin_xyz"]), args.solutions / f"{k}.npz"
        )
        pool.append(raw)
    out["both"] = {
        name: score(*(np.concatenate(parts) for parts in zip(*(r[name] for r in pool))))
        for name in pool[0]
    }
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
