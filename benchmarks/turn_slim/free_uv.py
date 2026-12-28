"""E12 control. Fix the sample surface, free the UV boundary and penalize large errors."""

import argparse
import json
from pathlib import Path

import numpy as np
from atlas import library, source
from fan_bound import grid
from material_ablation import raster_uv, score
from scipy.fft import dctn, idctn
from scipy.optimize import minimize


def differential(vertices, faces):
    v = vertices[faces]
    a, b = (v[:, 1:] - v[:, :1]).transpose(1, 0, 2)
    length = np.linalg.norm(a, axis=1)
    height = np.linalg.norm(np.cross(a, b), axis=1) / length
    shear = np.sum(a * b, axis=1) / length**2
    # For complex UV, p and q are conformal and anticonformal coefficients.
    c = 0.5 * (1 / length + 1j * shear / height)
    d = -0.5j / height
    return np.stack([-(c + d), c, d], axis=1)


def objective(uv, faces, coef, power, scale):
    p, q = (coef * uv[faces]).sum(1), (coef.conj() * uv[faces]).sum(1)
    r, s = np.sqrt(abs(p) ** 2 + 1e-14), np.sqrt(abs(q) ** 2 + 1e-14)
    gap = np.sqrt((r - 1) ** 2 + 1e-14)
    # max(|sigma_1-1|, |sigma_2-1|), using oriented sigma_2
    error = gap + s
    barrier = np.minimum(r - s - 0.05, 0)
    if scale:
        loss = (error / scale) ** power
        slope = power * loss / error
    else:
        # Normalize in the high power limit to avoid underflow and overflow.
        norm = error.max() * np.linalg.norm(error / error.max(), ord=power)
        loss = norm / len(error)
        slope = (error / norm) ** (power - 1)
    gp = (slope * (r - 1) / gap + 200 * barrier) * p / r
    gq = (slope - 200 * barrier) * q / s
    g = (coef.conj() * gp[:, None] + coef * gq[:, None]).ravel()
    idx = faces.ravel()
    du = np.bincount(idx, g.real, minlength=len(uv)) + 1j * np.bincount(
        idx, g.imag, minlength=len(uv)
    )
    return (loss + 100 * barrier**2).sum(), du


def sobolev(shape):
    # Screened inverse square root of the rectangular Neumann Laplacian.
    # All entries of this linear change of variables are free, including
    # holes. No energy or metrics are evaluated outside complete cells.
    y, x = (4 * np.sin(np.pi * np.arange(w) / (2 * w)) ** 2 for w in shape)
    factor = (0.0001 + y[:, None] + x[None, :]) ** (-0.5)

    def apply(z):
        return idctn(
            factor * dctn(z.reshape(shape), norm="ortho"), norm="ortho"
        ).ravel()

    return apply


def solve(
    xyz, mask, normal, lib, iterations, multiscale=False, *, cells=None, seed=None
):
    v, t = grid(xyz, mask)
    ids = source(xyz, mask, xyz)
    if cells is not None:
        if cells.shape != ids.shape or not np.all(
            (cells == ids).all(1) | (cells == ids[:, [1, 3, 0, 2]]).all(1)
        ):
            raise ValueError("Expected either diagonal on each original cell")
        ids = cells
        t = np.concatenate([ids[:, [0, 1, 2]], ids[:, [3, 2, 1]]])
    c = differential(v, t)
    pre = 1 / np.sqrt(
        np.maximum(1, np.bincount(t.ravel(), (abs(c) ** 2).ravel(), minlength=len(v)))
    )
    apply = sobolev(mask.shape) if multiscale else lambda z: z * pre
    uv = raster_uv(mask) if seed is None else seed.copy()
    best = score(xyz, uv, t, normal)
    history = []
    zeros = np.zeros(len(ids), dtype=np.int64)
    for power in [2, 4, 8, 16, 32]:
        base = uv.reshape(-1, 2).copy().view(np.complex128).ravel()
        scale = max(0.05, best["peak"])

        def fun(delta, base=base, power=power, scale=scale):
            loss, grad = objective(
                base + apply(delta.view(np.complex128)), t, c, power, scale
            )
            return loss, apply(grad).copy().view(float)

        res = minimize(
            fun,
            np.zeros(2 * len(v)),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": iterations, "maxcor": 6, "ftol": 1e-13},
        )
        for k in range(12):
            trial = uv + apply(res.x.view(np.complex128)).copy().view(float).reshape(
                uv.shape
            ) * (0.5**k)
            trial = np.ldexp(np.rint(np.ldexp(trial, 34)), -34)
            if not np.isfinite(trial).all() or abs(trial).max() > 2**18:
                continue
            if lib.atlas_check(len(ids), zeros, trial.reshape(-1, 2)[ids]):
                continue
            stats = score(xyz, trial, t, normal)
            if stats["peak"] <= best["peak"]:
                uv, best = trial, stats
                break
        history.append(
            {
                "power": power,
                "iterations": res.nit,
                "optimizer": res.message,
                "best": best,
            }
        )
    return polish(xyz, normal, lib, uv, history, ids, t, c, pre)


def polish(xyz, normal, lib, uv, history, ids, t, c, pre):
    # Keep all faces in the acceptance check. Eliminate inactive variables
    # from the last passes and include all neighbours of any variable.
    best = history[-1]["best"]
    zeros = np.zeros(len(ids), dtype=np.int64)
    for power in (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192):
        full = uv.reshape(-1, 2).copy().view(np.complex128).ravel()
        p, q = (c * full[t]).sum(1), (c.conj() * full[t]).sum(1)
        active = np.zeros(len(full), bool)
        active[t[abs(abs(p) - 1) + abs(q) >= 0.80 * best["peak"]]] = True
        for _ in range(2):
            active[t[active[t].any(1)]] = True
        incident = active[t].any(1)
        points, sub = np.unique(t[incident], return_inverse=True)
        sub = sub.reshape(-1, 3)
        coef = c[incident]
        origin = full[points]
        diag = pre[points] * active[points]

        def fun(delta, sub=sub, coef=coef, origin=origin, diag=diag, power=power):
            loss, g = objective(
                origin + diag * delta.view(np.complex128), sub, coef, power, 0
            )
            return loss, (diag * g).view(float)

        res = minimize(
            fun,
            np.zeros(2 * len(points)),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 200, "maxcor": 10, "ftol": 1e-14, "gtol": 1e-9},
        )
        for k in range(12):
            trial = uv.copy()
            trial.reshape(-1, 2)[points] += (
                res.x.reshape(-1, 2) * diag[:, None] * (0.5**k)
            )
            trial = np.ldexp(np.rint(np.ldexp(trial, 34)), -34)
            if not np.isfinite(trial).all() or abs(trial).max() > 2**18:
                continue
            if lib.atlas_check(len(ids), zeros, trial.reshape(-1, 2)[ids]):
                continue
            stats = score(xyz, trial, t, normal)
            if stats["peak"] <= best["peak"]:
                uv, best = trial, stats
                break
        history.append(
            {
                "power": power,
                "iterations": res.nit,
                "optimizer": res.message,
                "active": int(active.sum()),
                "best": best,
            }
        )
    return uv, history


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sheet", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--iterations", type=int, default=36)
    p.add_argument("--multiscale", action="store_true")
    args = p.parse_args()
    d = args.sheet
    pitch = json.loads((d / "SHEET-EXTRACT.json").read_text())["pitch_um"]
    u, h = solve(
        np.load(d / "xyz.npy") / pitch,
        np.load(d / "mask.npy").astype(bool),
        np.load(d / "normals.npy"),
        library(args.library),
        args.iterations,
        args.multiscale,
    )
    args.out.mkdir(exist_ok=True, parents=True)
    np.save(args.out / "uv.npy", u)
    (args.out / "metrics.json").write_text(json.dumps(h, indent=2, allow_nan=False))
    print(d.name, [round(e["best"]["peak"], 6) for e in h], flush=True)
