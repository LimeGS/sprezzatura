"""Acquire the adjacent E23 crop and verify the full overlap with the E22 crop."""

import argparse
import asyncio
import json
import mmap
import resource
import sys
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("benchmark", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(args.benchmark))
    import stage

    stage.CT_LO = np.array([21248, 4736, 3328])
    stage.CT_HI = np.array([21632, 5120, 3712])
    stage.W_LO = (stage.CT_LO - stage.SHIFT) // 2 - 1
    stage.W_HI = (stage.CT_HI - stage.SHIFT) // 2 + 1
    old = json.loads((args.prior / "frame.json").read_text())
    stage.PAYLOAD = {
        "ct": "c52bf1f89e1ac4b7649259b53cfaf5a44c04680c1105a7594ef7202890bbed48",
        "field": "b5b76e6b348f7bc810f2ccbf7c6dcf5767ff18d22214b1eaea74952b8cfeb9f7",
    }
    pinned = stage.check_payload

    def check(name, arr):
        pinned(name, arr)
        a = np.load(args.prior / (name + ".npy"), mmap_mode="r")
        lo, hi = (
            (stage.CT_LO, stage.CT_HI) if name == "ct" else (stage.W_LO, stage.W_HI)
        )
        if name == "ct":
            prior = np.array(old["ct_origin_xyz"])[::-1]
        else:
            prior = np.array(old["field_source_start_zyx"])
        end = np.minimum(hi, prior + np.array(a.shape))
        assert np.all(end > lo)
        for z in range(int(lo[0]), int(end[0])):
            x = a[
                z - prior[0],
                lo[1] - prior[1] : end[1] - prior[1],
                lo[2] - prior[2] : end[2] - prior[2],
            ]
            y = arr[z - lo[0], : end[1] - lo[1], : end[2] - lo[2]]
            if not np.array_equal(x, y):
                raise ValueError("Overlap mismatch")
            if z % 8 == 0:
                a._mmap.madvise(mmap.MADV_DONTNEED)
        print(
            name,
            "overlap verified",
            end - lo,
            "payload",
            stage.PAYLOAD[name],
            flush=True,
        )

    stage.check_payload = check
    args.jobs = 1
    args.ct_cache = None
    asyncio.run(stage.main(args))
    print("peak rss KiB", resource.getrusage(0).ru_maxrss)


if __name__ == "__main__":
    main()
