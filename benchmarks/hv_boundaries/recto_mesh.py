"""Extract local PHerc1447 patches with the unmodified native recto lock."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from numcodecs import blosc
from replay import CROPS, hold, lines, pilot


def patch(k, dense, cache, exe, out):
    info = CROPS[str(k)]
    src = dense / str(k)
    receipt = json.loads((src / "receipt.json").read_text())
    for name in ("ct.npy", "fibres.bin", "qual.npy"):
        if (
            hashlib.sha256((src / name).read_bytes()).hexdigest()
            != receipt["sha256"][name]
        ):
            raise ValueError("dense input changed")
    ct = np.load(src / "ct.npy")
    if hashlib.sha256(ct.tobytes()).hexdigest() != info["ct_sha256"]:
        raise ValueError("CT mismatch")
    raw = (cache / f"{k}.blosc").read_bytes()
    if hashlib.sha256(raw).hexdigest() != info["field_sha256"]:
        raise ValueError("field mismatch")
    w = np.frombuffer(blosc.decompress(raw), "<f4").reshape(64, 256, 256)
    xyz = np.array(info["xyz_chunk"]) * 128
    # Field origin at Y=480 CT voxels, two CT voxels per W sample.
    step = np.array([512, 512, 128])
    offset = (xyz + 64 - [0, 480, 0]) // step * step + [0, 480, 0] - xyz
    lo = np.maximum(-offset // 2, 0)
    hi = np.minimum((128 - offset) // 2, step // 2)
    w = w[tuple(slice(l, h) for l, h in zip(lo[::-1], hi[::-1], strict=True))]
    if min(w.shape) < 2 or not np.isfinite(w).all():
        raise ValueError("invalid block")
    level = float(np.floor(np.median(w)) + 0.5)
    traces = []
    buf = (src / "fibres.bin").read_bytes()
    if buf[:8] != b"SPZFIBR1":
        raise ValueError("trace format")
    for fam, p in lines(buf[8:]):
        traces.append(np.c_[np.full(len(p), fam), np.arange(len(p)) == 0, p])
    work = out / str(k)
    work.mkdir()
    np.save(work / "w.npy", np.ascontiguousarray(w))
    np.save(work / "origin.npy", (offset + 2 * lo).astype(float))
    np.save(work / "lines.npy", np.vstack(traces))
    counts = subprocess.check_output([exe, src, work, str(level)], text=True)
    print(k, level, counts.strip(), flush=True)
    (work / "native.json").write_text(
        json.dumps({"level": level, "counts": list(map(int, counts.split()))})
    )


if __name__ == "__main__":
    dense, cache, exe, out = map(Path, sys.argv[1:])
    out.mkdir(parents=True)
    for k in pilot + hold:
        patch(k, dense, cache, exe, out)
