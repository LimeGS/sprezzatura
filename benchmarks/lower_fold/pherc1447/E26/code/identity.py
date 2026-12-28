"""Same-level vs opposite-level distance around D. Only evaluate supported pilot pairs."""

import sys
from pathlib import Path

import numpy as np

from campaign import PILOT, ROOT, block, read, require, save
from metrics import closest, mesh, roi


def audit(out, archive):
    original = np.load(archive / "Dbase-anchors.npz")
    old = original["xyz"]
    un = original["unresolved_xyz"]
    old_near = original["distance_90_91"].min(1) <= 2
    require(len(old) == 20612 and len(un) == 2217, "reference cohort")
    refs = [old, un]
    for n in (90, 91):
        z = np.load(ROOT / f"refs/E23{n}.npz")
        refs.append(z["p"][roi(z["p"]) & (z["ct"] >= 80)])
    query = np.vstack(refs)
    chunks = np.cumsum(list(map(len, refs)))[:-1]
    results = {}
    for group in ("AB", "CD"):
        per = []
        for n in (90, 91):
            best = np.full(len(query), np.inf)
            for coord in sorted(PILOT):
                if coord[0] == 100:
                    continue
                name = block(coord)
                folder = out / "pilot" / name / group / name
                if read(folder / "done.json")["levels"][str(-n)]["status"] != "atlas":
                    continue
                p, t, _ = mesh(folder, n)
                # Discard triangles only if their AABB is outside the query box plus 2 voxels.
                use = (
                    (p[t].min(1) <= query.max(0) + 2)
                    & (p[t].max(1) >= query.min(0) - 2)
                ).all(1)
                if use.any():
                    best = np.minimum(best, closest(p, t[use], query)[0])
            per.append(best)
        distances = np.stack(per, axis=1)
        d, u, a, b = np.split(distances, chunks)
        near = d.min(1) <= 2
        same = original["source"] == -90 - u.argmin(1)
        close = u.min(1) <= 2
        record = {
            "near_any": int(near.sum()),
            "lost_vs_E25_control": int((old_near & ~near).sum()),
            "gained_vs_E25_control": int((near & ~old_near).sum()),
            "unresolved_same_nearest": int((close & same).sum()),
            "unresolved_other_nearest": int((close & ~same).sum()),
            "unresolved_both": int((u.max(1) <= 2).sum()),
        }
        for i, m in enumerate((a, b)):
            here = m[:, i] <= 2
            other = m[:, 1 - i] <= 2
            record[str(90 + i)] = {
                "anchors": len(m),
                "same_only": int((here & ~other).sum()),
                "other_only": int((other & ~here).sum()),
                "both": int((here & other).sum()),
                "neither": int((~here & ~other).sum()),
            }
        results[group] = record
    save(out / "identity.json", results)


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
