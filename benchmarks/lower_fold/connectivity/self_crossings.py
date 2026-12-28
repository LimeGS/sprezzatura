"""Compare proper self-crossings of a sparse correction with its starting mesh.

Only pairs with a moved face can change. Query all faces against a BVH of
incident faces twice. Exclude pairs sharing any vertex and count unordered
face-ID pairs, rather than counting edge witnesses. Same contact tolerances
and topology as audit_crossings.py. Omit --base-patch for the raw reference.
"""

import argparse
import json
import resource
import tempfile
from pathlib import Path

import numpy as np

from audit_crossings import compile_kernel, intersect, load, topo


def selected(lib, q, t, active):
    if not len(active):
        return np.empty(0, "i8"), np.empty((0, 3))
    pairs, xyz = intersect(lib, q, t, q, np.ascontiguousarray(t[active]))
    pairs[:, 1] = active[pairs[:, 1]]
    u = t[pairs[:, 0]]
    v = t[pairs[:, 1]]
    distinct = ~(u[:, :, None] == v[:, None, :]).any(axis=(1, 2))
    ids = np.sort(pairs[distinct], axis=1)
    key = ids[:, 0].astype("i8") * len(t) + ids[:, 1]
    vals, idx = np.unique(key, return_index=True)
    return vals, xyz[distinct][idx]


def compare(lib, a, p, t):
    q = a["p"]
    moved = (p != q).any(axis=1)
    active = np.flatnonzero(moved[t].any(axis=1))
    old, old_xyz = selected(lib, q, t, active)
    new, new_xyz = selected(lib, p, t, active)
    fixed = ~np.isin(old, new, assume_unique=True)
    created = ~np.isin(new, old, assume_unique=True)
    report = {
        "vertices": len(q),
        "faces": len(t),
        "moved_vertices": int(moved.sum()),
        "tested_faces": len(active),
        "before": len(old),
        "after": len(new),
        "new": int(created.sum()),
        "fixed": int(fixed.sum()),
        "persistent": int((~fixed).sum()),
    }
    data = {"moved": np.flatnonzero(moved), "tested_faces": active}
    for key, ids, xyz in [
        ("new", new[created], new_xyz[created]),
        ("fixed", old[fixed], old_xyz[fixed]),
        ("persistent", new[~created], new_xyz[~created]),
    ]:
        pair = np.column_stack(np.divmod(ids, len(t)))
        data[key + "_indices"] = pair
        data[key + "_witness_xyz"] = xyz
        if key != "persistent":
            tri = t[pair]
            data[key + "_faces"] = tri
            data[key + "_uv"] = np.stack([a["x"][tri], a["y"][tri]], axis=-1)
    return report, data


def audit(refs, base, patches, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "base": [str(s) for s in base],
        "patches": [str(s) for s in patches],
        "scope": "Strict interior edge/triangle crossings on complete cells. Pairs involve a moved face and share no vertices. Collinear, endpoint and coplanar contacts excluded.",
        "uv_order": ["col", "row"],
        "face_order": "Complete cells in increasing reference row,column; NW first, SE second; NE-SW diagonal.",
    }
    data = {}
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        lib = compile_kernel(tmp)
        for k in [90, 91]:
            a = load(refs, base, k)
            p = load(refs, base + patches, k)["p"]
            t = topo(a)
            report[str(k)], sub = compare(lib, a, p, t)
            data.update({name + str(k): value for name, value in sub.items()})
            del a, p, t
    report["peak_mib"] = resource.getrusage(0).ru_maxrss / 1024
    np.savez(str(output) + ".npz", **data)
    Path(str(output) + ".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refs", type=Path, required=True)
    ap.add_argument("--base-patch", type=Path, action="append", default=[])
    ap.add_argument("--patch", type=Path, action="append", required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    audit(args.refs, args.base_patch, args.patch, args.output)
