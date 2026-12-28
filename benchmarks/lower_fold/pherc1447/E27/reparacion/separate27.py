"""Separating planes for one isolated inherited intersection, XYZ in voxels."""

import numpy as np
from campaign import require
from metrics import geom
from seam_check import independent

from assembled27 import BASE

GAP = 0.01


def axes(a, b):
    e = np.roll(a, -1, axis=-2) - a
    f = np.roll(b, -1, axis=-2) - b
    ij = np.cross(e[..., :, None, :], f[..., None, :, :])
    return np.concatenate(
        (
            np.cross(e[..., 0, :], e[..., 1, :])[..., None, :],
            np.cross(f[..., 0, :], f[..., 1, :])[..., None, :],
            ij.reshape((*a.shape[:-2], 9, 3)),
        ),
        axis=-2,
    )


def clearance(a, b):
    x = axes(a, b)
    norm = np.linalg.norm(x, axis=-1)
    x = x / np.maximum(norm, 1e-12)[..., None]
    origin = a.mean(-2, keepdims=True)
    u = (a - origin) @ x.swapaxes(-1, -2)
    v = (b - origin) @ x.swapaxes(-1, -2)
    return np.maximum(u.min(-2) - v.max(-2), v.min(-2) - u.max(-2)).max(-1)


def options(a, b, gap=GAP):
    k = 4096
    i = np.arange(k)
    z = 2 * (i + 0.5) / k - 1
    h = np.sqrt(1 - z * z)
    theta = i * np.pi * (3 - np.sqrt(5.0))
    direct = axes(a, b)
    vec = np.vstack(
        [direct, -direct, np.column_stack((h * np.cos(theta), h * np.sin(theta), z))]
    )
    norm = np.linalg.norm(vec, axis=1)
    vec = vec[norm > 1e-12] / norm[norm > 1e-12, None]
    xyz = np.vstack((a, b))
    p = (xyz - xyz.mean(0)) @ vec.T
    p[:3] += gap / 2
    p[3:] -= gap / 2
    lo, hi = p.min(0), p.max(0)

    def displacement(shift):
        diff = shift - p
        diff[:3] = np.minimum(diff[:3], 0.0)
        diff[3:] = np.maximum(diff[3:], 0.0)
        return diff

    for _ in range(52):
        mid = (lo + hi) * 0.5
        below = displacement(mid).sum(0) < 0
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    moves = displacement((lo + hi) / 2).T[..., None] * vec[:, None, :]
    order = np.argsort((moves**2).sum((1, 2)))
    return moves[order]


def local(p, f, idx):
    active = np.isin(f, idx).any(1)
    lo = p[f[active]].min((0, 1)) - 1.00001
    hi = p[f[active]].max((0, 1)) + 1.00001
    keep = ((p[f].min(1) <= hi) & (p[f].max(1) >= lo)).all(1)
    return f[keep].copy(), active[keep]


def proper(p, f, active):
    xyz = p[f]
    li, ri = np.where(
        active[:, None]
        & np.all(xyz.max(1)[:, None] >= xyz.min(1)[None, :], axis=-1)
        & np.all(xyz.min(1)[:, None] <= xyz.max(1)[None, :], axis=-1)
    )
    keep = li != ri
    li, ri = li[keep], ri[keep]
    # Include proper crossings of faces sharing a single vertex.
    bad = np.isfinite(independent(xyz[li], xyz[ri])).all(1)
    shared = (f[li, :, None] == f[ri, None, :]).any((1, 2))
    gaps = clearance(xyz[li[~shared]], xyz[ri[~shared]])
    return int(bad.sum()), float(gaps.min(initial=1e10))


def trial(n):
    with np.load(BASE / f"base{n}.npz") as data:
        p, f, idx, fr = [data[k] for k in ("p", "f", "pair", "frozen")]
    require(len(idx) == 1, "single conflict")
    a, b = idx[0]
    verts = f[[a, b]].ravel()
    xyz0 = p[verts].copy()
    forbid = np.isin(verts, fr)
    moves = options(*p[f[[a, b]]])
    fg, active = local(p, f, verts)
    normals = geom(p, fg[active])[2]
    print("neighborhood", len(fg), int(active.sum()), proper(p, fg, active), flush=True)
    for j, d in enumerate(moves):
        if (np.linalg.norm(d, axis=1) > 1).any() or (d[forbid] != 0).any():
            continue
        p[verts] = xyz0 + d
        normal = geom(p, fg[active])[2]
        if ((normal * normals).sum(1) <= 0).any():
            continue
        count, gap = proper(p, fg, active)
        if j < 8:
            print(j, count, gap, d.tolist(), flush=True)
        if count or gap < 1e-8:
            continue
        moved = verts[np.any(d != 0, axis=1)]
        print("solution", moved, p[moved], j, gap, flush=True)
        np.savez(
            BASE / f"patch{n}.npz",
            indices=moved,
            xyz_vox=p[moved],
            original_vox=xyz0[np.any(d != 0, axis=1)],
            pair=idx,
            rank=np.int64(j),
            local_separation=np.float64(gap),
        )
        return
    raise ValueError("no solution")


if __name__ == "__main__":
    trial(90)
