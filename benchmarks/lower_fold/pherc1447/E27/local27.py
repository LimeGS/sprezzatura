"""Read only the pinned, raw CT and Blosc field cache of E26 R2."""

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
from numcodecs import blosc

BASE = Path(__file__).resolve().parent
R = Path(os.getenv("R", BASE.parent / "E26/ensayos/R2")).resolve()
sys.path.insert(0, str(R / "code"))
from campaign import PILOT, block, digest, read, require, save

__all__ = [
    "BASE",
    "PILOT",
    "TOOLS",
    "R",
    "block",
    "digest",
    "inputs",
    "parent",
    "read",
    "require",
    "save",
    "tag",
    "tasks",
]

TOOLS = R / "run/retry-kit/tools"
blosc.set_nthreads(1)
ALTERNATE = (168, 9, 5)


def parent(c, group):
    name = block(c)
    return (
        R / ("h14" + group) / name
        if c == ALTERNATE
        else R / "run/pilot" / name / group / name
    )


def inputs(d, ct=True):
    lo, hi = [
        np.array(d[k])
        for k in (
            ["ct_lo_zyx", "ct_hi_zyx"] if ct else ["input_lo_zyx", "input_hi_zyx"]
        )
    ]
    step = np.array([128] * 3 if ct else [64, 256, 256])
    out = np.empty(tuple(hi - lo), np.uint8 if ct else "<f4")
    path = (
        R
        / "run/cache"
        / (
            "698c5b1a32434e07d31ded3a70ec3e6a"
            if ct
            else "b1e7fbf4d4e4e0392d2d2ff9fe5eea2a"
        )
    )
    proofs = d["ct_sources" if ct else "field_sources"]
    for index in np.ndindex(*((hi - 1) // step - lo // step + 1)):
        key = lo // step + index
        s = "_".join(map(str, key))
        if ct and proofs[s] == "sparse-fill":
            chunk = np.zeros(step, "u1")
        else:
            b = (path / (s + ".bin")).read_bytes()
            raw = memoryview(b)[32:]
            require(hashlib.sha256(raw).hexdigest() == proofs[s] == b[:32].hex(), s)
            chunk = np.frombuffer(
                raw if ct else blosc.decompress(bytes(raw)), out.dtype
            ).reshape(step)
        base = key * step
        a, z = np.maximum(lo, base), np.minimum(hi, base + step)
        out[tuple(map(slice, a - lo, z - lo))] = chunk[
            tuple(map(slice, a - base, z - base))
        ]
    return out


def tasks():
    for c in sorted(PILOT):
        for group in ("AB", "CD"):
            for n in (90, 91):
                yield c, group, n


def tag(c, g, n):
    return f"{block(c)}-{g}-{n}"
