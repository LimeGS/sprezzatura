"""E20 whole-OBJ replay using frozen ray profiles and an independent reference.

Input arrays are little-endian C-order snapshots, one record per vertex
or triangle. See recto_reconstruction.md. Do not optimize using the test
depths stored in the fourth and fifth columns of the ray records.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from fan_bound import audit
from recto_joint import bands, fit, guarded


def read(p, width, dtype="<f8"):
    return np.memmap(p, mode="r", dtype=dtype).reshape(-1, width)


def stats(e):
    return {
        "n": len(e),
        "mean": float(np.mean(e)),
        "p95": float(np.percentile(e, 95)),
        "maximum": float(np.max(e)),
        "over": int(np.sum(e > 0.01)),
    }


def constrain(x, n, tri, target):
    # Build a safe depth box for each triangle. Projection onto any test
    # direction changes by <=2r*(|a|+|b|)+4r^2 if each node moves <=r.
    budget = np.abs(target)
    for i in range(0, len(tri), 65000):
        t = tri[i : i + 65000]
        t = t[np.any(budget[t] > 0, axis=1)]
        a, b, c = x[t].transpose(1, 0, 2)
        u = b - a
        v = c - a
        cross = np.cross(u, v)
        ns = n[t].sum(1)
        projected = abs((cross * ns).sum(1)) / np.maximum(
            1e-14, np.linalg.norm(ns, axis=1)
        )
        length = np.linalg.norm(u, axis=1) + np.linalg.norm(v, axis=1)
        r = 0.32 * projected / np.maximum(length, 1e-14)
        # Reserve clearance for the CT trajectory and adjacent triangles.
        np.minimum.at(budget, t.ravel(), np.repeat(r, 3))
    return -budget


def run(base, scan, so, out, steps, weight, cap, strict=False):
    t0 = time.perf_counter()
    x = read(base.with_suffix(".pos"), 3)
    n = read(base.with_suffix(".rays"), 6)
    uv = read(scan.with_suffix(".uv"), 2)
    tri = read(base.with_suffix(".tri"), 3, "<i4")
    ct = read(scan.with_suffix(".ct"), 31, "<f4")
    phase = read(scan.with_suffix(".field"), 9, "<f4")
    if not len(x) == len(n) == len(uv) == len(ct) == len(phase):
        raise ValueError("Mismatched ray snapshots")
    target = np.empty(len(x))
    for i in range(0, len(x), 8192):
        j = slice(i, i + 8192)
        target[j] = guarded(bands(ct[j], strict=strict), phase[j], cap)
    if strict:
        if cap > 1.49:
            raise ValueError("Travel exceeds strict audit range")
        target = constrain(x, n[:, :3], tri, target)
    out.mkdir(exist_ok=False, parents=True)
    result = {
        "nodes": len(x),
        "faces": len(tri),
        "mobile": int(np.count_nonzero(target)),
    }
    for tag, count in [("original", 0), ("fit", steps)]:
        shift, err, log = fit(
            so, x, n[:, :3], uv, tri, target, count, weight, 1.20 if strict else 0.2
        )
        r = stats(err)
        r.update(steps=int(log[2]), moved=int(np.sum(abs(shift[:, 0]) > 1e-9)))
        for col, label in [(3, "half"), (4, "threshold")]:
            sel = np.isfinite(n[:, col])
            d = np.abs(n[sel, col] - shift[sel, 0])
            r[label] = {
                "n": len(d),
                "mean": float(d.mean()),
                "p95": float(np.quantile(d, 0.95)),
                "worse": int((d > np.abs(n[sel, col]) + 1e-9).sum()),
            }
        print(tag, r, flush=True)
        result[tag] = r
        if count:
            np.save(out / "shift.npy", shift)
        np.save(out / (tag + ".npy"), err)
    v = x + n[:, :3] * shift[:, 0, None]
    bound = audit(v, tri)
    (out / "fan.json").write_text(json.dumps(bound, indent=2))
    result.update(lower=bound["lower_bound"], seconds=time.perf_counter() - t0)
    (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["base", "scan", "so", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--strict", action="store_true")
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--weight", type=float, default=0.0025)
    p.add_argument("--cap", type=float, default=1.0)
    print(run(**vars(p.parse_args())))
