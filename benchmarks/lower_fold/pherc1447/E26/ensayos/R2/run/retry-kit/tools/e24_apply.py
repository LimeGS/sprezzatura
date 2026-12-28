"""Paired E24 on one complete native field tile. XYZ in CT voxel units."""

import numpy as np
from scipy.ndimage import gaussian_filter

from experiment24 import Scan, ct_update


def paired(field, start, ct, ct_origin, turn, step, *, smooth_only=False):
    if turn["h"] != -1 or turn["phase"] != 0 or step != 1.016:
        raise ValueError("Unexpected winding frame")
    scan = Scan.__new__(Scan)
    scan.co = np.rint(np.asarray(ct_origin) / 8.64).astype(int)
    scan.ct = ct
    scan.axis = np.array(turn["umbilicus"]) / 8.64
    if scan.co[0] % 2 or not np.allclose(scan.co * 8.64, ct_origin):
        raise ValueError("CT parity or origin mismatch")
    pos = [
        np.arange(k, k + d) * 2 + i
        for k, d, i in zip(start[::-1], field.shape[::-1], (0, 480, 0))
    ]
    x, y, z = pos

    def angle(s):
        a, b = (np.interp(z[s], scan.axis[:, 2], scan.axis[:, i]) for i in [0, 1])
        return (
            np.arctan2(
                y[None, :, None] - b[:, None, None], x[None, None, :] - a[:, None, None]
            )
            / (2 * np.pi)
        ) % 1

    raw = field.astype(float) / step
    for j in range(0, len(z), 8):
        s = slice(j, j + 8)
        raw[s] += 90 + angle(s)
    # A branch cut belongs to the chart, not to the material. Keep its
    # integer jump out of smoothing by filtering the winding values alone
    # inside the angular guard. Elsewhere use E24 on the unwrapped scalar.
    smooth = gaussian_filter(raw, 1.0)
    lo_at_cut = False
    for j in range(0, len(z), 8):
        s = slice(j, j + 8)
        theta = angle(s)
        if ((theta < 0.01) | (theta > 0.99)).any():
            lo_at_cut = True
    if lo_at_cut:
        g = gaussian_filter(field.astype(float) / step, 1.0)
        for j in range(0, len(z), 8):
            s = slice(j, j + 8)
            theta = angle(s)
            sel = (theta < 0.01) | (theta > 0.99)
            smooth[s][sel] = (g[s] + 90 + theta)[sel]
        del g
    out = np.empty_like(field)
    changed = 0
    peak = 0.0
    for j in range(0, len(z), 4):
        stop = min(len(z), j + 4)
        a, b = max(j - 4, 0), min(stop + 4, len(z))
        slab = smooth[a:b].transpose(2, 1, 0)
        if smooth_only or slab.min() > 0.50 or slab.max() < -1.50:
            trial = slab
        else:
            coords = np.empty(slab.shape + (3,), dtype=np.int32)
            coords[..., 0] = x[:, None, None]
            coords[..., 1] = y[None, :, None]
            coords[..., 2] = z[None, None, a:b]
            trial = ct_update(scan, coords, slab)
        values = trial[:, :, j - a : stop - a].transpose(2, 1, 0)
        s = slice(j, stop)
        theta = angle(s)
        if lo_at_cut:
            values = np.where((theta < 0.003) | (theta > 0.997), smooth[s], values)
        delta = np.abs(values - smooth[s])
        changed += int((delta > 1e-7).sum())
        peak = max(peak, float(delta.max()))
        out[s] = (values - 90 - theta) * step
    if peak > 0.14000001 or not np.isfinite(out).all():
        raise ValueError("Invalid common field")
    return out, {
        "smooth_only": smooth_only,
        "nodes": out.size,
        "adjusted": changed,
        "max_ct_shift_turns": peak,
        "angular_guard": lo_at_cut,
    }


def ct_bounds(lo, hi, origin, spacing, ct0, shape):
    # Keep even CT parity. floor(500 * 17.28 / 8.64) gives 999 on x86.
    if not (
        np.allclose(origin, [0, 4147.2, 0], rtol=0, atol=1e-6)
        and np.allclose(spacing, 17.28, rtol=0, atol=1e-6)
        and np.allclose(ct0, 0.0, rtol=0, atol=1e-6)
    ):
        raise ValueError("Expected the PHerc1447 native field frame")
    first = 2 * np.asarray(lo) + [0, 480, 0]
    last = 2 * (np.asarray(hi) - 1) + [0, 480, 0]
    return np.maximum(0, first - 24), np.minimum(shape, last + 25)
