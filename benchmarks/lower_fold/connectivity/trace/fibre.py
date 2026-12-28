"""E23 native CT line continuity screen at preselected archived lattice locations."""

import argparse
import json
import mmap
import resource
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter


def unit(q):
    return q / np.maximum(1.0e-8, np.linalg.norm(q, axis=-1, keepdims=True))


def dot(a, b):
    return (a * b).sum(-1)


def angle(a, b):
    return np.rad2deg(np.arcsin(np.clip(abs(dot(a, b)), 0, 1)))


def prepare(joint, accepted, k, sites=None):
    a = np.load(joint / f"{k}.npz")
    b = np.load(accepted / f"accepted{k}.npz")
    y, x = a["row"], a["col"]
    y0, x0 = y.min(), x.min()
    q = a["old_xyz"]
    lookup = np.full((y.max() - y0 + 1, x.max() - x0 + 1), -1, "i4")
    lookup[y - y0, x - x0] = np.arange(len(y))
    changed = lookup[b["row"] - y0, b["col"] - x0]
    if np.any(changed < 0) or not np.array_equal(q[changed], b["old_xyz"]):
        raise ValueError("Patch mismatch")
    q[changed] = b["new_xyz"]
    select = (y % 6 == 0) & (x % 6 == 0)
    if sites is not None:
        select[:] = False
        for cy, cx, xyz in sites:
            select |= (x - cx) ** 2 + (y - cy) ** 2 <= 400
            select |= np.sum((q - np.asarray(xyz, "f4")) ** 2, axis=1) <= 400
    i = np.flatnonzero(
        select
        & (y - y0 >= 6)
        & (x - x0 >= 6)
        & (y - y0 < lookup.shape[0] - 6)
        & (x - x0 < lookup.shape[1] - 6)
    )
    u, v = y[i] - y0, x[i] - x0
    good = np.ones(len(i), bool)
    for j in range(-6, 7):
        good &= (lookup[u + j, v] >= 0) & (lookup[u, v + j] >= 0)
    n = unit(a["normals"][i])
    good &= np.linalg.norm(n, axis=1) > 0.999
    data = {"row": y[i], "col": x[i], "xyz": q[i], "W": n}
    for s in (3, 6):
        rx = q[lookup[u, v + s]] - q[lookup[u, v - s]]
        ry = q[lookup[u + s, v]] - q[lookup[u - s, v]]
        cr = np.cross(rx, ry)
        good &= np.linalg.norm(cr, axis=1) > 0.2 * s * s
        data["mesh" + str(s)] = unit(cr)
    print("input", k, len(q), len(changed), len(i), int(good.sum()), flush=True)
    return {key: v[good] for key, v in data.items()}


D = np.arange(-5, 6, dtype="i4")
G = np.indices((7, 7, 7)).reshape(3, -1).T[:, ::-1].copy().astype("f4") - 3


def tensor(ct, points):
    # Gaussian derivative sigma .78 truncated at radius 2. Tensor averages
    # a 7x7x7 neighborhood weighted at the true subvoxel location.
    sort = points[:, 2].argsort()
    val = np.empty(points.shape, "f4")
    basis = np.empty((len(points), 3, 3), "f4")
    for j in range(0, len(sort), 256):
        idx = sort[j : j + 256]
        p = points[idx]
        t = np.rint(p).astype("i4")
        x, y, z = (a[:, None] + D for a in t.T)
        g = ct[z[:, :, None, None], y[:, None, :, None], x[:, None, None, :]].astype(
            "f4"
        )
        ct._mmap.madvise(mmap.MADV_DONTNEED)
        grad = []
        for ax in (3, 2, 1):
            o = np.eye(4, dtype=int)[ax]
            d = gaussian_filter(g, (0, 0.78, 0.78, 0.78), order=o, radius=2)
            grad.append(d[:, 2:-2, 2:-2, 2:-2].reshape(len(idx), -1))
        grad = np.stack(grad, axis=2)
        w = np.exp(
            -((G[None, :, :] - (p - t).astype("f4")[:, None, :]) ** 2).sum(2)
            / (2 * 1.8**2)
        )
        w /= w.sum(1, keepdims=True)
        T = grad.swapaxes(-2, -1) @ (w[:, :, None] * grad)
        val[idx], basis[idx] = np.linalg.eigh(T)
    return val, basis


def run(args, k, sites=None):
    data = prepare(args.joint, args.accepted, k, sites)
    ct = np.load(args.volumes / "ct.npy", mmap_mode="r")
    origin = np.array(
        json.loads((args.volumes / "frame.json").read_text())["ct_origin_xyz"], "f4"
    )
    p = data["xyz"] - origin
    ok = (np.minimum(p, np.array(ct.shape[::-1]) - 1 - p) >= 10).all(1)
    data = {key: v[ok] for key, v in data.items()}
    p = p[ok]
    val, basis = tensor(ct, p)
    f = basis[:, :, 0]
    good = (
        (val[:, 1] >= 9) & (val[:, 1] >= 2 * val[:, 0]) & (val[:, 1] >= 0.1 * val[:, 2])
    )
    for label in ("mesh3", "mesh6", "W"):
        data["angle_" + label] = angle(f, data[label])
    data.update(values=val, basis=basis, good=good)
    np.savez(args.out / f"scan{k}.npz", **data)
    print("sampled", k, len(p), good.sum(), resource.getrusage(0).ru_maxrss, flush=True)
    for label in ("mesh3", "mesh6", "W"):
        a = data["angle_" + label][good]
        print(
            k,
            label,
            np.percentile(a, [50, 90, 95, 99]),
            int((a >= 30).sum()),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("joint", "accepted", "volumes", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for k in [90, 91]:
        run(args, k)
