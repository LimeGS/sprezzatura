"""Constrain new close approaches between matched anchors on opposite turns.

This is a discrete clearance test for E22 and E23. Preserve the 7-voxel clearance of each anchor whose nearest opposite
anchor was at least 7 voxels away. Existing close neighborhoods may
remain close. Test both directions, including stationary anchors. Audit intersections separately on the complete mesh.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from audit_crossings import load


def guard(p, q, lower=7.0):
    changed = [np.any(a != b, axis=1) for a, b in zip(p, q)]
    moved = [np.flatnonzero(k) for k in changed]
    log = []
    original = [cKDTree(a) for a in p]
    for iteration in range(12):
        pairs = []
        for i in (0, 1):
            j = 1 - i
            k = moved[i]
            if len(k) == 0:
                continue
            fixed = cKDTree(q[j])
            cand = cKDTree(q[i][k]).sparse_distance_matrix(
                fixed, lower, output_type="ndarray"
            )
            u, v = k[cand["i"]], cand["j"]

            def previously_clear(i, idx):
                unique, inv = np.unique(idx, return_inverse=True)
                return (
                    original[1 - i].query(p[i][unique], distance_upper_bound=lower)[0]
                    >= lower
                )[inv]

            ok = (previously_clear(i, u) | previously_clear(j, v)) & (cand["v"] < lower)
            if i == 1:
                ok &= ~changed[j][v]
            if ok.any():
                pairs.append(np.column_stack((u[ok], v[ok]))[:, :: 1 if i == 0 else -1])
        if not pairs:
            break
        u, v = np.concatenate(pairs).T
        log.append([len(u), len(np.unique(u)), len(np.unique(v))])
        diff = q[0][u] - q[1][v]
        d = np.linalg.norm(diff, axis=1)
        if (d < 1e-7).any():
            raise ValueError("Degenerate separation")
        step = ((lower + 0.003 - d) / d)[:, None] * diff
        for i, (ix, other) in enumerate([(u, v), (v, u)]):
            for k in np.unique(ix):
                if not changed[i][k]:
                    continue
                use = np.flatnonzero(ix == k)
                worst = use[d[use].argmin()]
                scale = 0.5 if changed[1 - i][other[worst]] else 1.0
                q[i][k] = (q[i][k] + (1 - 2 * i) * scale * step[worst]).astype("f4")
    else:
        raise ValueError("Clearance did not converge")
    return log


def apply(ref, original, patches, dest):
    dest.mkdir(exist_ok=False, parents=True)
    meshes = [load(ref, original, n) for n in (90, 91)]
    old = [a["p"] for a in meshes]
    q = [load(ref, original + patches, n)["p"] for n in (90, 91)]
    previous = [a.copy() for a in q]
    event = guard(old, q)
    report = {"close_pair_rounds": event}
    for i, n in enumerate([90, 91]):
        use = (old[i] != q[i]).any(1)
        changed = np.linalg.norm(q[i] - previous[i], axis=1)
        report[n] = {
            "repaired": int((changed > 0).sum()),
            "max_adjustment": float(changed.max()),
            "moved": int(use.sum()),
        }
        np.savez(
            dest / f"accepted{n}.npz",
            row=meshes[i]["y"][use],
            col=meshes[i]["x"][use],
            old_xyz=old[i][use].astype("f4"),
            new_xyz=q[i][use].astype("f4"),
        )
    (dest / "clearance.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ref", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--original", type=Path, action="append", default=[])
    cli.add_argument("--patches", type=Path, action="append", required=True)
    apply(**vars(cli.parse_args()))
