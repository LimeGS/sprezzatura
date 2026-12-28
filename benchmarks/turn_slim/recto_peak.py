"""Refine the active UV patches of a complete turn. Keep all derivatives and boundaries."""

import argparse
import json
from pathlib import Path

import numpy as np
from free_uv import differential
from recto_embedding import boundary, verify
from recto_turn import read, stats
from scipy.optimize import minimize


def score(uv, t, c):
    p = abs((c * uv[t]).sum(1))
    q = abs((c.conj() * uv[t]).sum(1))
    if not (p > q).all():
        raise ValueError("Invalid orientation")
    return abs(p - 1) + q


def energy(uv, t, c, power, scale):
    # Penalize small and inverted signed singular values consistently with
    # large stretch. A small continuation below zero supplies a gradient.
    p = (c * uv[t]).sum(1)
    q = (c.conj() * uv[t]).sum(1)
    r = np.sqrt(abs(p) ** 2 + 1e-22)
    s = np.sqrt(abs(q) ** 2 + 1e-22)
    d = np.sqrt((r - 1) ** 2 + 1e-18)
    e = (d + s) / scale
    barrier = np.minimum(r - s - 0.002, 0)
    energy = e**power + 100 * barrier**2
    g = power / scale * e ** (power - 1)
    dp = ((r - 1) / d * g + 200 * barrier) * p / r
    dq = (g - 200 * barrier) * q / s
    z = (c.conj() * dp[:, None] + c * dq[:, None]).ravel()
    ids = t.ravel()
    return energy.sum(), np.bincount(ids, z.real, minlength=len(uv)) + 1j * np.bincount(
        ids, z.imag, minlength=len(uv)
    )


def refine(x, tri, uv, errors, level, border, iterations, rings=0):
    active = np.zeros(len(x), bool)
    active[tri[errors >= level]] = True
    for _ in range(rings):
        active[tri[active[tri].any(1)]] = True
    if border.ndim == 1:
        active[border] = False
    incident = active[tri].any(1)
    if not incident.any():
        return []
    ids, t = np.unique(tri[incident], return_inverse=True)
    t = t.reshape(-1, 3)
    c = differential(x[ids], t)
    pre = active[ids] / np.sqrt(np.bincount(t.ravel(), (abs(c) ** 2).ravel()))
    z = uv[ids]
    history = []
    err = score(z, t, c)
    for power in [2, 4, 8, 16, 32]:
        scale = max(err.max(), 1.0e-4)

        def fun(y, scale=scale, power=power, origin=z):
            loss, d = energy(origin + pre * y.view(complex), t, c, power, scale)
            return loss, (pre * d).view(float)

        res = minimize(
            fun,
            np.zeros(len(z) * 2),
            method="L-BFGS-B",
            jac=True,
            options={
                "maxiter": iterations,
                "ftol": 1e-14,
                "gtol": 1e-11,
                "maxcor": 8,
                "maxls": 50,
            },
        )
        move = pre * res.x.view(complex)
        # Local line search. Damp only the vertices of failed faces. The
        # acceptance check recomputes ALL triangles incident to a free node.
        for k in range(36):
            y = z + move
            p = (c * y[t]).sum(1)
            q = (c.conj() * y[t]).sum(1)
            bad = (abs(p) <= abs(q)) | (abs(abs(p) - 1) + abs(q) > scale * (1 + 1e-11))
            if not bad.any():
                if border.ndim == 2:
                    from scipy.spatial import cKDTree

                    endpoints, local = np.unique(border, return_inverse=True)
                    local = local.reshape(-1, 2)
                    pos = uv[endpoints].copy()
                    _, which, where = np.intersect1d(
                        endpoints, ids, return_indices=True
                    )
                    pos[which] = y[where]
                    a, b = pos[local].T
                    mid = (a + b) * 0.5
                    pairs = cKDTree(np.c_[mid.real, mid.imag]).query_pairs(
                        abs(a - b).max() * 1.001, output_type="ndarray"
                    )
                    i, j = pairs.T
                    keep = (local[i, :, None] != local[j, None, :]).all((1, 2))
                    i, j = i[keep], j[keep]

                    def side(i, z, a=a, b=b):
                        return ((b[i] - a[i]).conj() * (z - a[i])).imag

                    cross = (side(i, a[j]) * side(i, b[j]) <= 0) & (
                        side(j, a[i]) * side(j, b[i]) <= 0
                    )
                    if cross.any():
                        nodes = np.unique(border[np.r_[i[cross], j[cross]]])
                        zbad = np.isin(ids, nodes)
                        if zbad.any() and abs(move[zbad]).max() > 1.0e-13:
                            move[zbad] *= 0.5 if k < 25 else 0.0
                            continue
                new = score(y, t, c)
                if new.max() <= err.max():
                    z, err = y, new
                break
            move[np.unique(t[bad])] *= 0.5 if k < 25 else 0.0
        history.append([level, power, int(res.nit), len(t), float(err.max())])
    uv[ids] = z
    errors[incident] = err
    return history


def run(base, scan, start, out, levels, iterations, free=False, rings=0):
    x = read(base.with_suffix(".pos"), 3)
    n = read(base.with_suffix(".rays"), 6)
    t = read(base.with_suffix(".tri"), 3, "<i4")
    u0 = read(scan.with_suffix(".uv"), 2)
    move = np.load(start / "shift.npy")
    v = x + n[:, :3] * move[:, 0, None]
    u = (u0 + move[:, 1:]).copy().view(complex).ravel()
    edges = boundary(t)
    border = np.unique(edges)

    def check(u):
        return np.concatenate(
            [
                score(u, f, differential(v, f))
                for f in (t[i : i + 70000] for i in range(0, len(t), 70000))
            ]
        )

    e = check(u)
    before = stats(e)
    hist = []
    for level in levels:
        hist.extend(
            refine(v, t, u, e, level, edges if free else border, iterations, rings)
        )
        print(level, stats(e), flush=True)
    move[:, 1:] = u.view(float).reshape(-1, 2) - u0
    e2 = check((u0 + move[:, 1:]).copy().view(complex).ravel())
    np.testing.assert_allclose(e2, e, rtol=1e-8, atol=1e-8)
    embedding = verify(u0 + move[:, 1:], t)
    out.mkdir(exist_ok=False, parents=True)
    np.save(out / "shift.npy", move)
    np.save(out / "fit.npy", e2)
    r = {
        "embedding": embedding,
        "before": before,
        "after": stats(e2),
        "history": hist,
        "boundary": len(border),
    }
    (out / "result.json").write_text(json.dumps(r, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ["base", "scan", "start", "out"]:
        parser.add_argument(k, type=Path)
    parser.add_argument("--rings", type=int, default=0)
    parser.add_argument("--free", action="store_true")
    parser.add_argument("--levels", type=float, nargs="+", default=[8.0, 4.0, 2.5])
    parser.add_argument("--iterations", type=int, default=100)
    run(**vars(parser.parse_args()))
