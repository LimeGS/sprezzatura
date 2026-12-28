"""Local UV-only minimax search on complete turns. Preserve all XYZ shifts."""

import argparse
import json
from pathlib import Path

import numpy as np
from free_uv import differential
from recto_embedding import boundary, verify
from recto_peak import score
from recto_recheck import recheck
from recto_turn import read, stats


def side(a, b, c):
    return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (
        b[..., 1] - a[..., 1]
    ) * (c[..., 0] - a[..., 0])


def improve(x, t, uv, err, level, sweeps, seed):
    rng = np.random.default_rng(seed)
    edges = boundary(t).astype(int)
    a, b = uv[edges].transpose(1, 0, 2).copy()
    pool = np.flatnonzero(err > level)
    ids = np.unique(t[pool])
    lookup = {int(i): [] for i in ids}
    for face in np.flatnonzero(np.isin(t, ids).any(1)):
        for v in t[face]:
            if int(v) in lookup:
                lookup[int(v)].append(face)
    neighbours = {}
    for j, (u, v) in enumerate(edges):
        neighbours.setdefault(u, []).append(j)
        neighbours.setdefault(v, []).append(j)

    def valid(i, pt):
        for k in neighbours.get(i, []):
            j = edges[k].sum() - i
            q = uv[j]
            mn = np.minimum(pt, q)
            mx = np.maximum(pt, q)
            use = ((np.maximum(a, b) >= mn) & (np.minimum(a, b) <= mx)).all(1)
            indices = np.flatnonzero(use)
            vv = edges[indices]
            hit = indices[~((vv == i) | (vv == j)).any(1)]
            c, h = a[hit], b[hit]
            if (
                (side(pt, q, c) * side(pt, q, h) <= 0)
                & (side(c, h, pt) * side(c, h, q) <= 0)
            ).any():
                return False
        return True

    def move(i):
        rows = np.asarray(lookup[i])
        faces = t[rows]
        coeff = differential(x, faces)
        old = err[rows].max()
        trial = uv[i] + rng.normal(size=(800, 2)) * np.exp(
            rng.uniform(-5, 1.7, size=(800, 1))
        )
        v = np.tile(uv[faces][None], (len(trial), 1, 1, 1))
        v[:, faces == i] = trial[:, None]
        z = v.view(complex).reshape(len(trial), len(faces), 3)
        p = abs((coeff * z).sum(2))
        q = abs((coeff.conj() * z).sum(2))
        val = abs(p - 1) + q
        peak = val.max(1)
        ok = ((p - q) > 0.001).all(1) & (peak < old - 1.0e-7)
        if not ok.any():
            return
        for j in np.argsort(np.where(ok, peak, np.inf))[:40]:
            if not ok[j]:
                break
            if not valid(i, trial[j]):
                continue
            uv[i] = trial[j]
            err[rows] = val[j]
            for k in neighbours.get(i, []):
                a[k], b[k] = uv[edges[k]]
            return

    history = []
    for _ in range(sweeps):
        eligible = pool[np.argsort(-err[pool])[:12]]
        for i in np.unique(t[eligible]):
            move(i)
        history.append(float(err.max()))
        print(len(history), history[-1], flush=True)
    return history


def run(prefix, source_uv, safe, start, out, level, sweeps, seed):
    x = read(prefix.with_suffix(".pos"), 3)
    n = read(prefix.with_suffix(".rays"), 6)
    t = read(prefix.with_suffix(".tri"), 3, "<i4")
    u0 = read(source_uv, 2)
    shift = np.load(start / "shift.npy")
    v = x + n[:, :3] * shift[:, 0, None]
    uv = u0 + shift[:, 1:]

    def check():
        u = uv.copy().view(complex).ravel()
        return np.concatenate(
            [
                score(u, f, differential(v, f))
                for f in (t[i : i + 65536] for i in range(0, len(t), 65536))
            ]
        )

    err = check()
    before = stats(err)
    hist = improve(v, t, uv, err, level, sweeps, seed)
    shift[:, 1:] = uv - u0
    uv = u0 + shift[:, 1:]
    result = check()
    np.testing.assert_allclose(result, err, rtol=1e-8, atol=1e-8)
    embedding = verify(uv, t)
    out.mkdir(parents=True, exist_ok=False)
    np.save(out / "shift.npy", shift)
    np.save(out / "fit.npy", result)
    report = {
        "before": before,
        "after": stats(result),
        "embedding": embedding,
        "history": hist,
        "seed": seed,
        "level": level,
        "sweeps": sweeps,
    }
    (out / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    proof = recheck(prefix, source_uv, safe, out)
    (out / "recheck.json").write_text(json.dumps(proof, indent=2, allow_nan=False))
    if not proof["physical_and_embedding_checks"]:
        raise ValueError("Invalid physical or UV map")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["prefix", "source_uv", "safe", "start", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--level", type=float, default=1.5)
    p.add_argument("--sweeps", type=int, default=32)
    p.add_argument("--seed", type=int, default=3)
    run(**vars(p.parse_args()))
