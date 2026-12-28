"""Recheck downloaded patches, final UV, crossing IDs and the baseline without the full CT."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from assemble import key, svd_metric, triangles
from extra.extent import keys


def nonoverlap(tri):
    # Bidirectional separating axis test. A shared edge has zero positive area.
    tri = tri.astype(float) - tri[0, 0]
    edge = np.roll(tri, -1, axis=1) - tri
    signed = edge[:, 0, 0] * edge[:, 1, 1] - edge[:, 0, 1] * edge[:, 1, 0]
    if np.any(signed <= 0):
        raise ValueError("Nonpositive UV triangle")
    centers = tri.mean(1)
    radii = np.linalg.norm(tri - centers[:, None], axis=2).max(1)
    pairs = cKDTree(centers).query_pairs(2 * radii.max(), output_type="ndarray")
    low, high = tri.min(1), tri.max(1)
    p, q = pairs.T
    possible = (low[p] < high[q]).all(1) & (low[q] < high[p]).all(1)
    for i in range(0, len(pairs), 10000):
        ix = np.arange(i, min(i + 10000, len(pairs)))
        a, b = pairs[ix[possible[ix]]].T
        if not len(a):
            continue

        def separate(a, b):
            d = tri[b, None] - tri[a, :, None]
            proj = edge[a, :, None, 0] * d[..., 1] - edge[a, :, None, 1] * d[..., 0]
            return (proj.max(2) <= 1.0e-9).any(1)

        if not (separate(a, b) | separate(b, a)).all():
            raise ValueError("UV overlap")
    return float(signed.min())


def run(work):
    folder = work / "delivery"
    report = json.loads((folder / "results.json").read_text())
    metric = json.loads((folder / "uv.json").read_text())
    union = json.loads((work / "union.json").read_text())
    ids = [set(), set()]
    for scope in ("core", "outer"):
        for i, stage in enumerate(("before", "after")):
            ids[i].update(keys(np.load(work / "verify" / scope / f"{stage}.npz")))
    if (
        ids[1] - ids[0]
        or list(map(len, ids)) != report["crossings"]
        or report["crossings"] != union["proper_crossings"]
    ):
        raise ValueError("Unexpected crossing change")
    raw = np.load(work / "raw.npz")
    core = np.load(work / "verify/core/before.npz")

    def order(a):
        return np.lexsort(
            np.column_stack([a["uv90"].reshape(-1, 6), a["uv91"].reshape(-1, 6)]).T
        )

    i, j = order(raw), order(core)
    for k in raw.files:
        np.testing.assert_array_equal(raw[k][i], core[k][j])
    vals = [[], []]
    counts = np.zeros(5, int)
    determinant = {}
    for n, sites in [(90, ("contact", "edge", "pair")), (91, ("pair",))]:
        delta = dict(np.load(folder / f"delta{n}.npz"))
        full = dict(np.load(folder / f"accepted{n}.npz"))
        before, after = delta["before"] >= 80, delta["after"] >= 80
        counts += [
            len(before),
            before.sum(),
            after.sum(),
            (before & ~after).sum(),
            (after & ~before).sum(),
        ]
        idx = key(delta["row"], delta["col"])
        complete = key(full["row"], full["col"])
        if not ((np.diff(idx) > 0).all() and (np.diff(complete) > 0).all()):
            raise ValueError("Unsorted or repeated keys")
        pos = np.searchsorted(complete, idx)
        np.testing.assert_array_equal(complete[pos], idx)
        np.testing.assert_array_equal(full["new_xyz"][pos], delta["new_xyz"])
        used = []
        for site in sites:
            root = f"{site}{n}"
            z = dict(np.load(folder / f"{root}.npz"))
            r, c = np.nonzero(z["changed"])
            y, x = z["origin_rc"]
            ids0 = key(y + r, x + c)
            used.extend(ids0)
            pos = np.searchsorted(idx, ids0)
            for stage in ["old_xyz", "new_xyz"]:
                np.testing.assert_array_equal(delta[stage][pos], z[stage][r, c])
            allfaces = triangles(z["mask"], z["mask"])
            determinant[root] = nonoverlap(z["adjusted_uv"].reshape(-1, 2)[allfaces])
            f = triangles(z["mask"], z["changed"])
            for i, (a, b) in enumerate([("old_xyz", "uv"), ("new_xyz", "adjusted_uv")]):
                vals[i].append(svd_metric(z[a], z[b], f))
        np.testing.assert_array_equal(np.sort(used), idx)
    np.testing.assert_array_equal(
        counts,
        [report[k] for k in ["n", "ct80_before", "ct80_after", "lost", "gained"]],
    )
    for i in [0, 1]:
        dist = np.concatenate(vals[i])
        if len(dist) != report["faces"]:
            raise ValueError("Face count mismatch")
        np.testing.assert_allclose(
            np.percentile(dist, [50, 95, 100]), metric["all"][2 * i], atol=1.0e-6
        )
    print(
        "Consistent baseline, union, patch addresses, CT counters, scale and UV overlap checks."
    )
    print("Minimum oriented UV determinants", determinant)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
