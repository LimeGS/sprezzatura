"""Check the final geometry at A after adjusting close approaches."""

import json
import sys
from pathlib import Path

import numpy as np

from crossing_check import audit


def confirm(work, volumes, axis):
    folder = work / "contact_final"
    folder.mkdir(exist_ok=True)
    for name in ("fill.npz", "opt.npz"):
        (folder / name).write_bytes((work / "contact" / name).read_bytes())
    src = dict(np.load(work / "core/accepted90.npz"))
    np.savez(
        folder / "accepted90.npz", **{k: v[src["col"] < 3000] for k, v in src.items()}
    )
    evidence = audit(
        volumes, axis, dict(np.load(work / "verify/core/before.npz")), folder
    )
    (work / "contact_check.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    confirm(*map(Path, sys.argv[1:4]))
