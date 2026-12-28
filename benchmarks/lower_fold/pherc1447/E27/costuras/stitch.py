"""Compress a reproducible seam into face masks, sparse XYZ updates and twin half-edges."""

import sys
import time
from pathlib import Path

import numpy as np

from baseline import KEYS, MID, ORIGIN, WIDTH, require, save, tiles
from fusion import base, border, inside

OFFSET = np.array([0.5, -4.5, -1.0])


def twins(points: np.ndarray, edge: np.ndarray, owner: np.ndarray) -> tuple:
    # Keys only. Do not overwrite the individual source corner or UV indices.
    xyz, idx = np.unique(points[edge].reshape(-1, 3), axis=0, return_inverse=True)
    e = idx.reshape(-1, 2)
    require((e[:, 0] != e[:, 1]).all(), "degenerate edge")
    key = np.min(e, axis=1) * len(xyz) + np.max(e, axis=1)
    ids = np.argsort(key)
    y = key[ids]
    at = np.flatnonzero(y[1:] == y[:-1])
    i, j = ids[at], ids[at + 1]
    valid = (e[i] == e[j, ::-1]).all(1) & (owner[i] != owner[j])
    valid &= np.r_[True, y[1:] != y[:-1]][at] & np.r_[y[1:] != y[:-1], True][at + 1]
    a, b = i[valid], j[valid]
    fail = np.ones(len(edge), bool)
    fail[a] = fail[b] = False
    return a, b, fail


def build(data: list, shift: np.ndarray, *, one_ulp: bool = False):
    starts, p, rep, ambig, _ = base(data)
    canonical = p[rep]
    masks = [
        ((canonical[q.t + starts[i]].mean(1) >= MID + shift) == KEYS[i]).all(1)
        for i, q in enumerate(data)
    ]
    cut, origin, names, face = border(data, starts, masks)
    if one_ulp:
        from align import numerical

        close = numerical(canonical, cut)
    a, b, failed = twins(canonical, cut, names)
    mid = canonical[cut].mean(1)
    near = inside(mid, 6)
    use = near[a]
    a, b = a[use], b[use]
    pairs = np.stack((a, b), axis=1)
    edges = cut[pairs]
    xyz = p.copy()
    xyz[edges.ravel()] = canonical[edges.ravel()]
    require(np.array_equal(xyz[edges[:, 0]], xyz[edges[:, 1, ::-1]]), "XYZ pair")
    moved = np.flatnonzero(np.any(xyz != p, axis=1))
    dist = np.linalg.norm(xyz[moved] - p[moved], axis=1)
    # Preserve source triangles in the selected core plus a guard band. Keep each seam face.
    keep = []
    for i, (q, mask) in enumerate(zip(data, masks)):
        points = xyz[q.t + starts[i]]
        sel = mask & (
            (points.max(1) >= ORIGIN - 2) & (points.min(1) < ORIGIN + 2 * WIDTH + 2)
        ).all(1)
        sel[face[pairs[names[pairs] == i]]] = True
        keep.append(sel)
    report = {
        "shift_xyz": shift.tolist(),
        "ambiguous": len(ambig),
        "unmatched_core": int((failed & inside(mid)).sum()),
        "unmatched_guard": int((failed & near).sum()),
        "unmatched_outer_halo": int((failed & ~near).sum()),
        "natural_border_core": int(inside(xyz[origin].mean(1)).sum()),
        "paired_guard": len(edges),
        "paired_core": int(inside(mid[a]).sum()),
        "pair_length_core_um": float(
            np.linalg.norm(xyz[edges[:, 0, 0]] - xyz[edges[:, 0, 1]], axis=1)[
                inside(mid[a])
            ].sum()
            * 8.64
        ),
        "updated_vertices": len(moved),
        "max_shift_vox": float(dist.max(initial=0)),
        "triangles": sum(int(x.sum()) for x in keep),
        "inputs": [q.sha for q in data],
        "blocks": [q.path.parent.name for q in data],
    }
    if one_ulp:
        report["one_ulp"] = close
    return report, {
        "starts": starts,
        "keep": np.concatenate(keep),
        "face_starts": np.cumsum([0] + [len(q.t) for q in data]),
        "indices": moved,
        "xyz_vox": xyz[moved],
        "twin_edges": edges,
        "twin_faces": face[pairs],
        "twin_tiles": names[pairs],
        "failed_xyz": canonical[cut[failed & near]],
        "failed_tiles": names[failed & near],
    }


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        start = time.monotonic()
        report, out = build(tiles(tag[:2], int(tag[2:])), OFFSET)
        report["seconds"] = time.monotonic() - start
        save(Path(f"zip-{tag}.json"), report)
        np.savez_compressed(f"zip-{tag}.npz", **out)
        print(
            tag,
            {k: v for k, v in report.items() if k not in ("inputs", "blocks")},
            flush=True,
        )
