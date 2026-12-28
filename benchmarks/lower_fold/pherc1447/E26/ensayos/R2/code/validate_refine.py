"""Check undirected incidence and map strict child hits back to their exact source pair."""

import tempfile
from pathlib import Path

import numpy as np

from campaign import require, save
from metrics import compile_kernel, intersect
from overlap import root


def audit(lib, p, t):
    edges = np.sort(t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
    scale = len(p)
    ids, count = np.unique(
        edges[:, 0].astype("i8") * scale + edges[:, 1], return_counts=True
    )
    require(count.max() == 2, "nonmanifold edge")
    a = ids[count == 1]
    boundary = np.stack((a // scale, a % scale), 1)
    hits, _ = intersect(lib, p, t, p, t)
    i, j = hits[hits[:, 0] < hits[:, 1]].T
    keep = ~(t[i, :, None] == t[j, None, :]).any((1, 2))
    return boundary, np.stack((i[keep], j[keep]), 1), np.stack((i, j), 1)


with tempfile.TemporaryDirectory() as td:
    lib = compile_kernel(Path(td))
    results = {}
    for tag in ("AB90", "AB91", "CD90", "CD91"):
        with (
            np.load(root / f"layers-{tag}.npz") as a,
            np.load(root / f"refined-{tag}.npz") as b,
        ):
            old, source, source_all = audit(lib, a["xyz_vox"], a["tri"].astype("i4"))
            new, hits, child_all = audit(lib, b["xyz_vox"], b["tri"])
            require(np.array_equal(old, new), "boundary")
            parent = np.unique(np.sort(b["parent_face"][hits], 1), axis=0)
            raw_parent = np.unique(np.sort(b["parent_face"][child_all], 1), axis=0)
            require(
                np.array_equal(np.unique(source_all, axis=0), raw_parent),
                "all strict parent pairs",
            )
            original = a["tri"][parent]
            separate = ~(original[:, 0, :, None] == original[:, 1, None, :]).any((1, 2))
            require(
                np.array_equal(np.unique(source, axis=0), parent[separate]),
                "source self-pairs",
            )
            require(
                np.array_equal(b["xyz_vox"][b["sample_vertex"]], a["sample_xyz_vox"])
                and np.array_equal(b["sample_ct"], a["ct"]),
                "lost CT sample",
            )
            results[tag] = {
                "boundary": len(old),
                "original_excluding_shared_vertices": source.tolist(),
                "all_strict": raw_parent.tolist(),
                "source_pairs": parent.tolist(),
                "child_pairs": hits.tolist(),
            }
            print(tag, results[tag], flush=True)
    save(root / "validated-refinement.json", results)
