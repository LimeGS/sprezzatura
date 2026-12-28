import hashlib
import json
import mmap
import sys
from pathlib import Path

import numpy as np
from numcodecs import blosc

blosc.set_nthreads(1)


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stage(root, cache):
    a = json.loads(next((root / "base100").glob("b_*/done.json")).read_text())
    b = json.loads(next((root / "block100").glob("b_*/done.json")).read_text())
    assert a["ct_sha256"] == b["ct_sha256"]
    for t, kind, cname, csize, dtype in [
        ("ct", "ct", "698c5b1a32434e07d31ded3a70ec3e6a", (128, 128, 128), "u1"),
        ("field", "input", "b1e7fbf4d4e4e0392d2d2ff9fe5eea2a", (64, 256, 256), "<f4"),
    ]:
        lo = np.array(a[kind + "_lo_zyx"])
        hi = np.array(a[kind + "_hi_zyx"])
        out = Path(t + ".npy")
        d = np.lib.format.open_memmap(
            out, "w+", dtype=dtype, shape=tuple(map(int, hi - lo))
        )
        assert a[t + "_sources"] == b[t + "_sources"]
        for key, h in a[t + "_sources"].items():
            p = cache / cname / (key + ".bin")
            c = np.array(list(map(int, key.split("_")))) * csize
            if h == "sparse-fill":
                continue
            with p.open("rb") as file:
                header = file.read(32)
                body = file.read()
            assert hashlib.sha256(body).hexdigest() == header.hex() == h
            v = np.frombuffer(
                blosc.decompress(body) if t == "field" else body, dtype
            ).reshape(csize)
            x, y = np.maximum(lo, c), np.minimum(hi, c + csize)
            d[tuple(map(slice, x - lo, y - lo))] = v[tuple(map(slice, x - c, y - c))]
            d.flush()
            d._mmap.madvise(mmap.MADV_DONTNEED)
            del v, body
        assert digest(out) == a[t + "_sha256"], (digest(out), a[t + "_sha256"])
        print(t, len(a[t + "_sources"]), digest(out), flush=True)


if __name__ == "__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
