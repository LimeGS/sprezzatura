"""Refine UV on both lower sectors with deterministic three-colour sweeps."""

import ctypes as C
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

import flat as f
from experiment import SurfaceUV
from measure import evaluate


def kernel():
    with tempfile.TemporaryDirectory() as td:
        dest = Path(td) / "refine.so"
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O3",
                "-fno-math-errno",
                "-fopenmp",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(dest),
            ],
            check=True,
        )
        op = C.CDLL(str(dest)).relax
        op.restype = None
        op.argtypes = [C.c_int] * 4 + [C.c_void_p] * 3
        return op


def relax(xyz, mask, uv, dest, rounds=3, rows=128):
    op = kernel()
    h, w = mask.shape
    # A vertex can depend on at most one more ring per colour.
    halo = 3 * rounds + 1
    for r in range(0, h, rows):
        end = min(h, r + rows)
        lo = max(0, r - halo)
        hi = min(h, end + halo)
        m = np.ascontiguousarray(mask[lo:hi], dtype="u1")
        p = np.ascontiguousarray(xyz[lo:hi], dtype="f8")
        u = np.array(uv[lo:hi, :], order="C", dtype="f8", copy=True)
        op(hi - lo, w, (-lo) % 3, rounds, m.ctypes.data, p.ctypes.data, u.ctypes.data)
        dest[r:end] = u[r - lo : end - lo]


def retest(test, uv, ids, rot):
    # Centred 48-pixel frame chords within the common unplaced UV map.
    x, y, a, _ = test.T
    x = x.astype(int)
    y = y.astype(int)
    M = (
        np.stack(
            [uv[y, x + 24] - uv[y, x - 24], uv[y + 24, x] - uv[y - 24, x]], axis=-1
        )
        / 48
    )
    J = f.matrix(rot[ids[y // f.S, x // f.S]]) @ M @ f.matrix(a)
    b = np.arctan2(J[:, 1, :], J[:, 0, :])
    rms, p95 = f.torsion(b.ravel())
    return {"windows": len(x), "rms_deg": rms, "p95_deg": p95}


def run(base, out, n, tag="native", model="guided", rounds=3):
    start = time.monotonic()
    xyz, mask, _ = f.source(base, n)
    data = np.load(out / f"{model}{n}.npz")
    d, ids, rot = data["d"], data["ids"], data["rot"]
    labels = np.repeat(np.repeat(ids, f.S, axis=0), f.S, axis=1)[
        : mask.shape[0], : mask.shape[1]
    ]
    uv = np.lib.format.open_memmap(
        out / f"{tag}{n}.npy", mode="w+", dtype="f8", shape=(*mask.shape, 2)
    )
    relax(xyz, mask, SurfaceUV(mask.shape, d), uv, rounds=rounds)
    uv.flush()
    print(n, "UV seconds", round(time.monotonic() - start, 2), flush=True)
    rec = evaluate(xyz, mask, uv, labels)
    test = np.load(out / f"base{n}.npz")["test"]
    res = {
        "metric": rec,
        "elapsed": time.monotonic() - start,
        "uncut": retest(test, uv, ids, rot * 0),
        "torsion": retest(test, uv, ids, rot),
    }
    (out / f"{tag}{n}.json").write_text(json.dumps(res, indent=2))
    print(n, res, flush=True)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    for turn in (90, 91):
        run(args.base, args.out, turn)
