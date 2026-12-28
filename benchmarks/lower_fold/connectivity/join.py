"""Match patch rows to both observation domains before counting the union."""

import argparse
from pathlib import Path

import numpy as np

from assemble import key
from audit_crossings import load


def run(replay, extra, work):
    for scope in ("core", "outer", "union", "union/refs"):
        (work / "aligned" / scope).mkdir(parents=True, exist_ok=True)
    for n in (90, 91):
        a = load(replay / "jointout", [replay / "out"], n)
        b = load(extra / "jointout", [], n)
        u = key(a["y"], a["x"])
        v = key(b["y"], b["x"])
        common, i, j = np.intersect1d(u, v, assume_unique=True, return_indices=True)
        if not len(common) or not np.array_equal(a["p"][i], b["p"][j]):
            raise ValueError("E22 mismatch in overlap")
        patch = [np.load(work / s / f"accepted{n}.npz") for s in ("core", "outer")]
        d = {k: np.concatenate([z[k] for z in patch]) for k in patch[0].files}
        w = key(d["row"], d["col"])
        if len(w) != len(np.unique(w)):
            raise ValueError("Duplicate changes")
        for scope, idx, src in [("core", u, a), ("outer", v, b)]:
            mask = np.isin(w, idx)
            pos = np.searchsorted(idx, w[mask])
            if not np.array_equal(src["p"][pos], d["old_xyz"][mask]):
                raise ValueError("Wrong baseline")
            np.savez(
                work / "aligned" / scope / f"accepted{n}.npz",
                **{k: arr[mask] for k, arr in d.items()},
            )
        np.savez(work / "aligned" / "union" / f"accepted{n}.npz", **d)
        _, index = np.unique(np.concatenate([u, v]), return_index=True)
        joined = {k: np.concatenate([a[k], b[k]])[index] for k in a}
        np.savez(
            work / "aligned/union/refs" / f"{n}.npz",
            row=joined["y"],
            col=joined["x"],
            old_xyz=joined["p"].astype("f4"),
        )
        print(n, len(common), len(index), len(w))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("replay", "extra", "work"):
        p.add_argument(arg, type=Path)
    run(**vars(p.parse_args()))
