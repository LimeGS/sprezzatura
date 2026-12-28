"""Check directed 7-voxel nearest-peer clearance for E23 candidate patches.

Each input crop is a fixed set of anchors. An event is counted at a vertex of
one turn when its nearest vertex on the other turn moves from >=7 to <7 CT
voxels. Both directions are tested. A pair may count in both directions.
This is a vertex diagnostic, not a continuous surface-distance guarantee.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

LIMIT = 7.0


def load(folder, n, base=None):
    with np.load(folder / f"{n}.npz") as src:
        row, col, xyz = [src[k] for k in ("row", "col", "old_xyz")]
    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite reference coordinates")
    if base:
        xyz = apply(row, col, xyz, base / f"accepted{n}.npz")
    return row, col, xyz


def apply(row, col, xyz, path):
    with np.load(path) as src:
        r, c, p, q = [src[k] for k in ("row", "col", "old_xyz", "new_xyz")]
    keys = row.astype("i8") << 32 | col
    target = r.astype("i8") << 32 | c
    j = np.searchsorted(keys, target)
    if not (
        (np.diff(keys) > 0).all()
        and (j < len(keys)).all()
        and np.array_equal(keys[j], target)
        and len(np.unique(j)) == len(j)
        and np.array_equal(xyz[j], p)
        and np.isfinite(q).all()
    ):
        raise ValueError(f"Patch source mismatch or repeated coordinate in {path}")
    result = xyz.astype(np.result_type(xyz.dtype, q.dtype), copy=True)
    result[j] = q
    return result


def nearest(x, y):
    """Exact Euclidean nearest peer, in double precision, with a single data tree."""
    return cKDTree(y).query(x)


def check(old, new, peer_old, peer_new):
    moved = (old != new).any(1)
    peer_changed = (peer_old != peer_new).any(1)
    # Static anchors farther than the limit from every changed peer, both
    # before and after, cannot change class. All moved anchors are queried.
    selected = moved.copy()
    if peer_changed.any():
        endpoints = np.vstack((peer_old[peer_changed], peer_new[peer_changed]))
        tree = cKDTree(endpoints)
        for i in range(0, len(old), 65536):
            sl = slice(i, i + 65536)
            d = tree.query(old[sl], distance_upper_bound=LIMIT)[0]
            selected[sl] |= d < LIMIT
    indexes = np.flatnonzero(selected)
    before, peer0 = nearest(old[indexes], peer_old)
    after, peer1 = nearest(new[indexes], peer_new)
    event = (before >= LIMIT) & (after < LIMIT)
    fixed = (before < LIMIT) & (after >= LIMIT)
    motion = moved[indexes]

    def describe(mask):
        a, b = before[mask], after[mask]
        return {
            "tested": len(a),
            "below_before": int((a < LIMIT).sum()),
            "below_after": int((b < LIMIT).sum()),
            "min_before": float(a.min()) if len(a) else None,
            "min_after": float(b.min()) if len(b) else None,
        }

    return {
        "anchors": len(old),
        "peer_anchors": len(peer_old),
        "checked_subset": describe(np.ones_like(event)),
        "moved": describe(motion),
        "static_affected": describe(~motion),
        "new_count": int(event.sum()),
        "new_static_count": int((event & ~motion).sum()),
        "fixed_count": int(fixed.sum()),
        "fixed_static_count": int((fixed & ~motion).sum()),
        "new": [
            {
                "anchor_index": int(indexes[i]),
                "moved": bool(motion[i]),
                "before": float(before[i]),
                "after": float(after[i]),
                "old_peer_index": int(peer0[i]),
                "new_peer_index": int(peer1[i]),
            }
            for i in np.flatnonzero(event)
        ],
    }


def audit(refs, baseline, patch):
    archive = {n: load(refs, n, baseline) for n in (90, 91)}
    result = {n: apply(*archive[n], patch / f"accepted{n}.npz") for n in (90, 91)}
    report = {}
    for n, k in ((90, 91), (91, 90)):
        row, col, p = archive[n]
        r, c, q = archive[k]
        out = check(p, result[n], q, result[k])
        for event in out["new"]:
            i = event["anchor_index"]
            j = event["old_peer_index"]
            h = event["new_peer_index"]
            event.update(
                uv=[int(col[i]), int(row[i])],
                old_peer_uv=[int(c[j]), int(r[j])],
                new_peer_uv=[int(c[h]), int(r[h])],
                old_xyz=p[i].tolist(),
                new_xyz=result[n][i].tolist(),
            )
        report[str(n)] = out
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("refs", type=Path, help="Source jointout directory")
    parser.add_argument("patch", type=Path, help="E23 patch directory")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--baseline",
        type=Path,
        help="E22 out directory; omit for extension with deltas already applied",
    )
    args = parser.parse_args()
    out = audit(args.refs, args.baseline, args.patch)
    out["limit_vox"] = LIMIT
    out["uv_order"] = ["column", "row"]
    out["scope"] = (
        "All changes of threshold status are counted. Absolute below-threshold counts cover only the indicated subsets."
    )
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(
        args.patch,
        [
            (n, out[n]["new_count"], out[n]["new_static_count"], out[n]["fixed_count"])
            for n in ("90", "91")
        ],
        flush=True,
    )
