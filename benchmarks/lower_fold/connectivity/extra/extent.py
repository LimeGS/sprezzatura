"""Union of two overlapping E23 intersection audits, keyed by both UV triangles."""

import argparse
import json
from pathlib import Path

import numpy as np


def keys(data):
    """Triangles have the same orientation and start vertex in every crop."""
    return [
        (tuple(map(tuple, a)), tuple(map(tuple, b)))
        for a, b in zip(data["uv90"], data["uv91"])
    ]


def groups(pairs):
    """Topological adjacency, not a count of independent physical tears.

    Neighbor pairs share an entire triangle on one turn and a full UV edge
    on the other. Tangency, missing quads and rejected edge-only contacts
    can split a crossing trace into multiple groups.
    """
    parent = list(range(len(pairs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    lookup = {}
    for i, pair in enumerate(pairs):
        for k in (0, 1):
            tri = pair[k]
            for j in range(3):
                edge = tuple(sorted((tri[j - 1], tri[j])))
                key = (k, pair[1 - k], edge)
                parent[find(i)] = find(lookup.setdefault(key, i))
    return np.array([find(i) for i in range(len(pairs))])


def combine(base, extension):
    old, other = keys(base), keys(extension)
    if len(set(old)) != len(old) or len(set(other)) != len(other):
        raise ValueError("Duplicate triangle pair within an audit")
    seen = {k: i for i, k in enumerate(old)}
    new = np.array([k not in seen for k in other], bool)
    lookup = [seen[k] for k in other if k in seen]
    for key in ("xyz90", "xyz91"):
        if not np.array_equal(base[key][lookup], extension[key][~new]):
            raise ValueError("Different geometry in the two audits")
    pairs = old + [k for k in other if k not in seen]
    xyz = np.concatenate([base["xyz"], extension["xyz"][new]])
    labels = groups(pairs)
    by_group = []
    for g in np.unique(labels[len(old) :]):
        mask = labels == g
        ps = xyz[mask]
        by_group.append(
            {
                "old_pairs": int(mask[: len(old)].sum()),
                "new_pairs": int(mask[len(old) :].sum()),
                "min_xyz": ps.min(0).tolist(),
                "max_xyz": ps.max(0).tolist(),
            }
        )
    ct = extension["ct"][new] >= 80
    seven = (
        ct
        & (extension["ct90"][new] >= 80).all(1)
        & (extension["ct91"][new] >= 80).all(1)
    )
    return {
        "original": len(old),
        "extension": len(other),
        "duplicates": len(lookup),
        "additional": int(new.sum()),
        "unique_pairs": len(pairs),
        "additional_ct80": int(ct.sum()),
        "additional_seven_ct80": int(seven.sum()),
        "additional_witness_x_gt_3455": int((extension["xyz"][new, 0] > 3455).sum()),
        "additional_nearest_minus91": int(
            (np.rint(extension["level"][new]) == -91).sum()
        ),
        "groups_with_additions": sorted(by_group, key=lambda d: -d["new_pairs"]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("extension", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with np.load(args.original) as base, np.load(args.extension) as other:
        report = combine(base, other)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
