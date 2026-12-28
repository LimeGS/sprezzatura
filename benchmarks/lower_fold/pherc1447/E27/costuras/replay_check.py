"""Rebuild the four selected patches in memory and compare every stored array."""

from pathlib import Path

import numpy as np

from baseline import read, require, tiles
from stitch import OFFSET, build

for tag in ("AB90", "AB91", "CD90", "CD91"):
    record, rebuilt = build(tiles(tag[:2], int(tag[2:])), OFFSET, one_ulp=True)
    saved = read(Path(f"stitch-{tag}.json"))
    saved.pop("seconds")
    require(record == saved, "metrics")
    with np.load(f"stitch-{tag}.npz") as stored:
        require(set(stored) == set(rebuilt), "keys")
        for k, v in rebuilt.items():
            require(v.dtype == stored[k].dtype and np.array_equal(v, stored[k]), k)
    print(tag, len(rebuilt), "arrays and all non-time metrics identical", flush=True)
