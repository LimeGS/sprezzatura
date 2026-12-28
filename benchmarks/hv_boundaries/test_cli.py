"""Exercise the native file and profile path with synthetic evidence only."""

import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def check(binary, root):
    p = Path(root)
    ct = np.full((56, 7, 9), 120, dtype=np.uint8)
    mask = np.ones_like(ct, dtype=bool)
    qual = np.zeros((*ct.shape, 2), dtype=np.float32)
    qual[:28, ..., 0] = 1
    qual[28:, ..., 1] = 1
    np.save(p / "ct.npy", ct)
    np.save(p / "validity.npy", mask)
    np.save(p / "qual.npy", qual)
    np.save(p / "rays.npy", [[4.0, 3.0, 27.0, 0.0, 0.0, 1.0]])
    with (p / "fibres.bin").open("wb") as f:
        f.write(b"SPZFIBR1")
        for fam, points in enumerate(
            ([[4, y, 25] for y in range(7)], [[x, 3, 30] for x in range(9)])
        ):
            f.write(struct.pack("<BI", fam, len(points)))
            f.write(np.asarray(points, dtype="<f4").tobytes())

    def run(mode="normal", bad=False):
        r = subprocess.run(
            [binary, root, "80", mode], check=False, capture_output=True, text=True
        )
        if bad != bool(r.returncode):
            raise RuntimeError(r.stderr or "unexpected exit status")
        return r.stdout.splitlines()[1:]

    for mode, depth, order in [
        ("normal", 0.5, 1),
        ("swap", 0.5, -1),
        ("reverse", -0.5, -1),
        ("both", -0.5, 1),
    ]:
        got = run(mode)
        if len(got) != 1 or list(map(float, got[0].split(","))) != [
            0,
            depth,
            order,
            1,
            120,
            0,
            0,
        ]:
            raise RuntimeError((mode, got))
    mask[27] = False
    np.save(p / "validity.npy", mask)
    if run():
        raise RuntimeError("transition crossed missing support")
    np.save(p / "qual.npy", qual[..., 0])
    run(bad=True)
    (p / "qual.npy").unlink()
    (p / "validity.npy").unlink()
    (p / "fibres.bin").write_bytes(b"SPZFIBR1\x00")
    run(bad=True)
    print(
        "Dense ZYX2, sign controls, invalid support, shape and truncation checks passed"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        check(sys.argv[1], root)
