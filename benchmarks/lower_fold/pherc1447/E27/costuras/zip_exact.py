"""Second-pass seam after canonicalising one-ULP numerical discrepancies."""

import sys
import time
from pathlib import Path

import numpy as np

from baseline import save, tiles
from stitch import OFFSET, build

if __name__ == "__main__":
    for tag in sys.argv[1:]:
        start = time.monotonic()
        report, out = build(tiles(tag[:2], int(tag[2:])), OFFSET, one_ulp=True)
        report["seconds"] = time.monotonic() - start
        save(Path(f"stitch-{tag}.json"), report)
        np.savez_compressed(f"stitch-{tag}.npz", **out)
        print(
            tag,
            {k: v for k, v in report.items() if k not in ("inputs", "blocks")},
            flush=True,
        )
