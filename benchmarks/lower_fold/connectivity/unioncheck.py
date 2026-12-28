"""Validate full post-update topology including shared rows of the two crops."""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from assemble import apply_to_original, key
from audit_crossings import compile_kernel, intersect, load, topo
from extra.clearance import audit
from self_crossings import compare
from solve import sample


def run(work, replay, inputs):
    folder = work / "aligned/union"
    refs = folder / "refs"
    cc = audit(refs, None, folder)
    result = {}
    stitched = work / "screen"
    stitched.mkdir(exist_ok=True)
    ct = np.load(inputs / "ct.npy", "r")
    co = np.array(json.loads((inputs / "frame.json").read_text())["ct_origin_xyz"])
    with tempfile.TemporaryDirectory() as tmp:
        lib = compile_kernel(tmp)
        both = []
        for n in (90, 91):
            a = load(refs, [], n)
            q = load(refs, [folder], n)["p"]
            t = topo(a)
            report, _ = compare(lib, a, q, t)
            clearance = cc[str(n)]
            if report["new"] or clearance["new_count"]:
                raise ValueError("New topology or clearance event")
            result[n] = {"selfcheck": report, "clearance": clearance}
            both.append((a["p"], q, t))
            old = np.load(replay / "out" / f"accepted{n}.npz")
            sub = dict(np.load(work / "aligned/core" / f"accepted{n}.npz"))
            ix = key(sub["row"], sub["col"]).argsort()
            sub = {k: v[ix] for k, v in sub.items()}
            sub["before"] = sample(ct, sub["old_xyz"] - co).astype("f4")
            sub["after"] = sample(ct, sub["new_xyz"] - co).astype("f4")
            np.savez(stitched / f"accepted{n}.npz", **apply_to_original(old, sub))
        (p, q, t), (u, v, f) = both
        orig = set(map(tuple, intersect(lib, p, t, u, f)[0]))
        final = set(map(tuple, intersect(lib, q, t, v, f)[0]))
        result["proper_crossings"] = [len(orig), len(final)]
        result["new_pairs"] = len(final - orig)
        if final - orig:
            raise ValueError("New intersections")
        print(result["proper_crossings"])
    (work / "union.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]))
