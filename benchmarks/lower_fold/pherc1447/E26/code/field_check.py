"""Compare raw and updated field nodes on the same support as the historical D core."""

import sys
from pathlib import Path

import numpy as np

from campaign import block, read, require, save
from edge import CT, FIELD, CTStore, Field, npy_hash


def compare(lab):
    from e24_apply import paired

    root = lab / "real100"
    original = lab / "monolith"
    metadata = read(original / "inputs/frame.json")
    start = np.array(metadata["field_source_start_zyx"])
    field = Field(FIELD, root / "cache")
    ct = CTStore(CT, root / "cache", sparse=True)
    result = {}
    for z in (168, 169):
        name = block((z, 9, 5))
        src = lab / "diag" / "pilot" / name / "CD"
        d = read(src / name / "done.json")
        c = read(src / "settings.json")
        lo = np.array(d["input_lo_zyx"])
        co = np.array(d["ct_lo_zyx"])
        w = field.read(lo, d["input_hi_zyx"])
        v = ct.read(co, d["ct_hi_zyx"])
        require(npy_hash(v) == d["ct_sha256"], "ct changed")
        new, _ = paired(w, lo, v, co[::-1] * 8.64, c["turn"], 1.016)
        require(npy_hash(new) == d["field_sha256"], "field changed")
        a = np.maximum(
            np.array([21570, 5056, 2884]) // 2 - [0, 240, 0], d["core_start_zyx"]
        )
        b = np.minimum(
            np.array([21710, 5236, 3028]) // 2 - [0, 240, 0], d["core_stop_zyx"]
        )
        for tag, arr in [("AB", w), ("CD", new)]:
            reference = np.load(original / tag / "inputs/W.npy")
            x = arr[tuple(map(slice, a - lo, b - lo))]
            y = reference[tuple(map(slice, a - start, b - start))]
            require(x.shape == y.shape and x.size > 0, "support")
            result[f"{z}-{tag}"] = {
                "nodes": x.size,
                "different": int((x != y).sum()),
                "max_abs": float(np.abs(x - y).max()),
            }
    save(lab / "d-diagnostic/field.json", result)


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
