"""E11/E12. Reconstruct every original face and score material and sampler separately."""

import argparse
import json
from pathlib import Path

import numpy as np
from fan_bound import grid
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve


def raster_uv(mask):
    y, x = np.indices(mask.shape, dtype=float)
    return np.stack((x, y), -1)


def clip(v, r):
    return v * np.minimum(
        1, r / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-20)
    )


def lattice(xyz, mask, step, radius):
    """Bilinear least squares fit per connected island. Coordinates in pitch units."""
    labels, _n = ndimage.label(mask)
    out = xyz.copy()
    for k, box in enumerate(ndimage.find_objects(labels), 1):
        m = labels[box] == k
        vals = xyz[box][m]
        if len(vals) < 4:
            continue
        ij = np.argwhere(m) / step
        y, x = ij.astype(int).T
        dy, dx = (ij % 1).T
        w = x.max() + 2
        idx = (y * w + x)[:, None] + [0, 1, w, w + 1]
        a = np.stack(((1 - dy) * (1 - dx), (1 - dy) * dx, dy * (1 - dx), dy * dx), 1)
        b = sparse.csr_matrix(
            (a.ravel(), idx.ravel(), np.arange(0, a.size + 1, 4)),
            shape=(len(y), (y.max() + 2) * w),
        )
        # Recenter the ridge around an affine fit, so a planar island stays planar.
        design = np.column_stack([ij, np.ones(len(y))])
        plane = design @ np.linalg.lstsq(design, vals, rcond=None)[0]
        c = spsolve(b.T @ b + 1e-8 * sparse.eye(b.shape[1]), b.T @ (vals - plane))
        out[box][m] = vals + clip(b @ c + plane - vals, radius)
    return out


def score(x, u, faces, normals):
    v = x.reshape(-1, 3)[faces]
    e = v[:, 1:] - v[:, :1]
    p = u.reshape(-1, 2)[faces]
    a = p[:, 1:] - p[:, :1]
    flips = int(np.count_nonzero(np.linalg.det(a) <= 0))
    if flips:
        raise ArithmeticError("UV inversion")
    j = np.linalg.solve(a, e)
    sv = 1 / np.linalg.svd(j, compute_uv=False)
    if not np.isfinite(sv).all():
        raise ArithmeticError("singular")
    err = np.max(abs(sv - 1), axis=1)
    cross = np.cross(e[:, 0], e[:, 1])
    normals = normals.reshape(-1, 3)[faces].sum(1)
    return {
        "triangles": len(faces),
        "over": int((err > 0.01).sum()),
        "peak": float(err.max()),
        "p95": float(np.quantile(err, 0.95)),
        "rms": float(np.sqrt(np.mean(err**2))),
        "expansion": float(max(0, sv.max() - 1)),
        "compression": float(max(0, 1 - sv.min())),
        "flips": flips,
        "disagreements": int(((cross * normals).sum(1) <= 0).sum()),
    }


def joint(anchor, start, recto, mask, faces, radius, uv_radius, iterations, weight):
    """Projected Adam, fixed sample positions. Both metrics enter the same objective."""
    import torch

    torch.set_num_threads(1)

    def tensor(v):
        return torch.tensor(
            np.nan_to_num(v.reshape(-1, v.shape[-1])), dtype=torch.float64
        )

    a, r, u0 = tensor(anchor), tensor(recto), tensor(raster_uv(mask))
    f = torch.as_tensor(faces)
    interior = torch.bincount(f.flatten(), minlength=len(a)) == 6
    dx = torch.nn.Parameter(tensor(start) - a)
    du = torch.nn.Parameter(torch.zeros_like(u0))
    solver = torch.optim.Adam([dx, du], lr=0.025)

    def energy(z, q):
        # z,q have two edge vectors per triangle. tr(G) and tr(G^-1)
        # via the adjugate of the 2x2 UV differential and squared area.
        v, w = z.unbind(1)
        (ux, uy), (vx, vy) = q[:, 0].unbind(1), q[:, 1].unbind(1)
        det = ux * vy - uy * vx
        area = torch.linalg.cross(v, w).square().sum(1)
        num = (
            (vy[:, None] * v - uy[:, None] * w).square()
            + (ux[:, None] * w - vx[:, None] * v).square()
        ).sum(1)
        return num * (1 / det.square() + 1 / area.clamp_min(1.0e-14)) - 4

    def edges(z):
        tri = z[f]
        return tri[:, 1:] - tri[:, :1]

    re = edges(r)

    def project(x, cap):
        x.mul_((cap / x.norm(dim=1, keepdim=True).clamp_min(1.0e-20)).clamp_max(1))

    for i in range(iterations):
        solver.param_groups[0]["lr"] = 0.025 * (1 - i / iterations) ** 0.8
        solver.zero_grad()
        q = edges(u0 + du)
        loss = (
            energy(edges(a + dx), q).sum()
            + weight * energy(re, q).sum()
            + 0.15 * dx.square().sum()
            + 0.02 * du.square().sum()
        )
        loss.backward()
        solver.step()
        with torch.no_grad():
            du[~interior] = 0
            project(dx, radius)
            project(du, uv_radius)
    out = anchor.copy()
    out[mask] += dx.detach().numpy().reshape(anchor.shape)[mask]
    return out, (u0 + du).detach().numpy().reshape((*mask.shape, 2))


def experiment(d, dest, pitch):
    dest.mkdir(exist_ok=True, parents=True)
    load = lambda name: np.load(d / (name + ".npy"))
    m = load("mask").astype(bool)
    n = load("normals")
    a = load("material_xyz") / pitch
    r = load("xyz") / pitch
    if not (np.isfinite(r[m]).all() and np.isfinite(a[m]).all()):
        raise ValueError("invalid pairs")
    _, t = grid(r, m)
    u0 = raster_uv(m)
    results = {}

    def log(tag, x, u):
        sx = np.linalg.norm(x[m] - a[m], axis=1)
        su = np.linalg.norm(u[m] - u0[m], axis=1)
        results[tag] = {
            "material": score(x, u, t, n),
            "sample": score(r, u, t, n),
            "max_move": float(sx.max()),
            "max_uv": float(su.max()),
        }
        print(
            d.name,
            tag,
            results[tag]["material"]["peak"],
            results[tag]["sample"]["peak"],
            flush=True,
        )

    log("E9", a, u0)
    for step in (4, 8, 12, 16, 20):
        log("E11-" + str(step), lattice(a, m, step, 0.5), u0)
    (dest / "lattice.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    return m, n, a, r, t, u0, log, results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("e9", type=Path)
    p.add_argument("e10", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=48)
    opt = p.parse_args()
    receipt = json.loads((opt.e9 / "SHEET-EXTRACT.json").read_text())
    pitch = receipt["pitch_um"]
    for f in ["xyz.npy", "normals.npy", "mask.npy"]:
        if (opt.e9 / f).read_bytes() != (opt.e10 / f).read_bytes():
            raise ValueError("support or samples changed")
    m, _n, a, r, t, u0, log, results = experiment(opt.e9, opt.output, pitch)
    start = np.load(opt.e10 / "material_xyz.npy") / pitch
    log("E10", start, u0)
    for weight in (0.25, 4):
        # Radius < 1/(2 sqrt(2)) gives ||grad(du)||_2 < 1 on every
        # right triangle. du is zero on the boundary and outside the mask.
        x, u = joint(a, start, r, m, t, 0.5, 0.24, opt.steps, weight)
        tag = "E12-" + str(weight)
        log(tag, x, u)
        np.savez(opt.output / (tag + ".npz"), material_xyz=x * pitch, uv=u)
    (opt.output / "metrics.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
