"""Compare mesh OBJ and resampled owned grid. Filter witnesses in the half-open core."""

import sys
import tempfile
from pathlib import Path

import numpy as np

from campaign import block, read, require, save
from metrics import compile_kernel, intersect, mesh

root = Path(__file__).resolve().parents[1]


def obj(folder):
    rows = folder.joinpath("sheet/mesh.obj").read_text().splitlines()
    p = (
        np.fromstring(
            " ".join(s[2:] for s in rows if s.startswith("v ")), sep=" "
        ).reshape(-1, 3)
        / 8.64
    )
    t = np.array(
        [
            [int(i.split("/")[0]) - 1 for i in s.split()[1:]]
            for s in rows
            if s.startswith("f ")
        ],
        dtype="i4",
    )
    meta = read(folder / "sheet/SHEET-EXTRACT.json")
    require(len(t) == meta["faces"] and len(p) == meta["vertices"], "OBJ")
    return p, t


def evaluate(lib, folder):
    d = read(folder / "done.json")
    lo, hi = [
        (np.array(d["core_" + k + "_zyx"]) * 2 + [0, 480, 0])[::-1]
        for k in ("start", "stop")
    ]
    res = {"solver": [x["converged"] for x in d["levels"].values()]}
    for stage in ("obj", "grid"):
        pair = []
        for n in (90, 91):
            p, t = (
                obj(folder / f"turn_-0{n}") if stage == "obj" else mesh(folder, n)[:2]
            )
            t = np.ascontiguousarray(t)
            pair.extend([p, t])
            ids, x = intersect(lib, p, t, p, t)
            a, b = ids.T
            keep = (a < b) & ~(t[a, :, None] == t[b, None, :]).any((1, 2))
            core = ((x >= lo) & (x < hi)).all(1)
            res[stage + str(n)] = {
                "total": int(keep.sum()),
                "core": int((keep & core).sum()),
            }
        _, x = intersect(lib, *pair)
        core = ((x >= lo) & (x < hi)).all(1)
        res[stage] = {"total": len(x), "core": int(core.sum())}
    return res


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        lib = compile_kernel(Path(td))
        for tag in sys.argv[1:]:
            for c in ((169, 9, 5), (169, 9, 6), (100, 5, 4)):
                b = block(c)
                src = (
                    root / tag / b
                    if tag in ("smooth", "unlock", "unrefined")
                    else root.parent / "merged/pilot" / b / tag / b
                )
                if not (src / "done.json").exists():
                    continue
                result = evaluate(lib, src)
                print(b, tag, result, flush=True)
                save(root / f"stages-{tag}-{b}.json", result)
