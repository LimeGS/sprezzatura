"""Offline comparison on matched TIFXYZ samples."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import flat as f
from measure import evaluate


class SurfaceUV:
    """Evaluate the bilinear displacement on demand. No 800 MiB UV buffer."""

    def __init__(self, shape, d):
        self.shape = (*shape, 2)
        self.dtype = np.dtype("f8")
        self.d = d

    def __getitem__(self, s):
        h, w, _ = self.shape
        yy = np.arange(h)[s[0]]
        xx = np.arange(w)[s[1]]
        y, x = yy // f.S, xx // f.S
        v = (yy % f.S)[:, None, None] / f.S
        u = (xx % f.S)[None, :, None] / f.S
        a = self.d[y[:, None], x]
        b = self.d[y[:, None], x + 1]
        c = self.d[y[:, None] + 1, x]
        e = self.d[y[:, None] + 1, x + 1]
        out = f.S * ((1 - v) * (a * (1 - u) + b * u) + v * (c * (1 - u) + e * u))
        out[:, :, 0] += xx
        out[:, :, 1] += yy[:, None]
        return out


def trial(base, out, n, name, weight, amount):
    tic = time.monotonic()
    archive = out / f"base{n}.npz"
    data = np.load(archive)
    xyz, mask, _g = f.source(base, n)
    d, ids, rot, res = f.layout(archive, 2, weight, amount)
    r0 = f.score(data["test"], d, np.zeros_like(ids), np.zeros(1))
    print(n, name, r0, res["torsion"], flush=True)
    labels = np.repeat(np.repeat(ids, f.S, axis=0), f.S, axis=1)[
        : mask.shape[0], : mask.shape[1]
    ]
    uv = SurfaceUV(mask.shape, d) if weight or amount else None
    rec = evaluate(xyz, mask, uv, labels)
    res.update(
        metric=rec,
        uncut=r0,
        elapsed=time.monotonic() - tic,
        weight=weight,
        amount=amount,
    )
    np.savez(out / f"{name}{n}.npz", d=d, ids=ids, rot=rot)
    (out / f"{name}{n}.json").write_text(json.dumps(res, indent=2))
    print(
        n,
        name,
        {
            k: round(v, 4)
            for k, v in rec.items()
            if k in ("p50_pct", "p95_pct", "rms_pct", "max_pct", "over_10_pct", "flips")
        },
        res["elapsed"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--turns", nargs="+", type=int, default=[90, 91])
    p.add_argument(
        "--fit", nargs=3, metavar=("LABEL", "WEIGHT", "METRIC"), action="append"
    )
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for n in args.turns:
        archive = args.out / f"base{n}.npz"
        if not archive.exists():
            f.prepare(args.base, n, archive)
        for name, weight, amount in args.fit or [("ref", 0, 0), ("guided", 0.8, 0.9)]:
            trial(args.base, args.out, n, name, float(weight), float(amount))
