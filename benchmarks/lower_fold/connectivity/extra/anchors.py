"""Extract the extension anchors, applying the final E22 deltas before saving."""

import argparse
import json
import resource
import sys
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("benchmark", "base", "patch", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(args.benchmark))
    from joint import anchors

    origin = np.array([3328, 4736, 21248])
    folder = args.output / "jointout"
    folder.mkdir(parents=True, exist_ok=True)
    report = {}
    for n in (90, 91):
        a = anchors(args.base / f"all{n}", origin - 1, (386, 386, 386))
        keys = a["row"].astype("i8") << 32 | a["col"]
        xyz = a["old_xyz"]
        with np.load(args.patch / f"accepted{n}.npz") as delta:
            if np.max(np.abs(delta["old_xyz"] - delta["new_xyz"]), initial=0) > 1:
                raise ValueError("A delta exceeds the extraction halo")
            ix = delta["row"].astype("i8") << 32 | delta["col"]
            j = np.searchsorted(keys, ix)
            ok = (j < len(keys)) & (keys[j.clip(max=len(keys) - 1)] == ix)
            if not np.array_equal(xyz[j[ok]], delta["old_xyz"][ok]):
                raise ValueError("Wrong source for E22 deltas")
            xyz[j[ok]] = delta["new_xyz"][ok]
        inside = ((xyz >= origin) & (xyz <= origin + 383)).all(1)
        a = {k: v[inside] for k, v in a.items()}
        xyz = a["old_xyz"]
        report[str(n)] = {
            "anchors": len(xyz),
            "applied": int(inside[j[ok]].sum()),
            "new": int((xyz[:, 0] > 3455).sum()),
        }
        np.savez(folder / f"{n}.npz", **a)
        del a, keys, xyz
    print(report, "peak KiB", resource.getrusage(0).ru_maxrss, flush=True)
    (folder / "receipt.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
