"""Extra sensitivity. Reweight patches with high individual stretch."""

import os
import sys
from pathlib import Path

import numpy as np
from local27 import save
from scipy import sparse
from scipy.sparse.linalg import splu

import patches
from patches import basis, solve, unit


def errors(uv, d, h, x):
    a = (uv[:, 1] - uv[:, 0]) / d
    b = (uv[:, 2] - uv[:, 0] - a * x) / h
    u, v = abs(a - 1j * b), abs(a + 1j * b)
    return np.maximum(abs(0.5 * (u + v) - 1), abs(0.5 * (u - v) - 1)), u <= v


def adjust(coords, t, adj):
    initial = solve(coords, t, adj)
    d, h, x = basis(coords[t])
    err, flipped = errors(initial, d, h, x)
    bad = int(np.sum((err > 0.25) | flipped))
    if not bad:
        return initial, False
    _, tri = np.unique(t, return_inverse=True)
    tri = tri.reshape(-1, 3)
    rows = np.repeat(np.arange(len(t)), 3)
    gx = np.stack((-1 / d, 1 / d, np.zeros(len(t))), axis=1)
    gy = np.stack(((x / d - 1) / h, -x / (d * h), 1 / h), axis=1)

    def gradient(data):
        return sparse.coo_matrix((data.ravel(), (rows, tri.ravel()))).tocsr()[:, 1:]

    g0, g1 = gradient(gx), gradient(gy)
    a = (initial[:, 1] - initial[:, 0]) / d
    b = (initial[:, 2] - initial[:, 0] - a * x) / h
    rot = unit(a - 1j * b)
    penalty = np.clip(err / 0.08, 1, 16)
    for _ in range(2):
        w = d * h * penalty
        m0, m1 = g0.T.multiply(w).tocsc(), g1.T.multiply(w).tocsc()
        factor = splu(
            (m0 @ g0 + m1 @ g1).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0
        )
        for _ in range(4):
            q = m0 @ rot + 1j * (m1 @ rot)
            uv = factor.solve(q.real) + 1j * factor.solve(q.imag)
            rot = unit(g0 @ uv - 1j * (g1 @ uv))
        sites = np.r_[0.0, uv][tri]
        candidate, inv = errors(sites, d, h, x)
        penalty = np.sqrt(penalty * np.clip(candidate / 0.08, 1, 16))
    ok = (
        int(np.sum((candidate > 0.25) | inv)) < bad
        and inv.sum() <= flipped.sum()
        and np.sum(d * h * candidate**2) <= 1.2**2 * np.sum(d * h * err**2)
    )
    return (sites, True) if ok else (initial, False)


def run(name):
    status = []

    def weighted(coords, t, adj):
        data, used = adjust(coords, t, adj)
        status.append(used)
        return data

    # Substitute only the patch solver for the controlled sensitivity.
    parent = Path.cwd()
    dest = parent / "weighted"
    dest.mkdir(exist_ok=True)
    os.chdir(dest)
    patches.solve = weighted
    try:
        patches.run(name)
        save(
            Path(name) / "accepted.json",
            {"accepted_patches": int(sum(status)), "count": len(status)},
        )
    finally:
        patches.solve = solve
        os.chdir(parent)


if __name__ == "__main__":
    run(sys.argv[1])
