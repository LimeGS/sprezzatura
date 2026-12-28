"""Audit continuity across same-OBJ edges, including UV chart cuts and pre-existing duplicated XYZ boundaries."""

from pathlib import Path

import numpy as np

from reference import KEYS, E, measure, require, save
from sampler import SeamSampler


def incidence(m):
    t = m["tri"]
    x = t.ravel().astype("i8")
    y = t[:, [1, 2, 0]].ravel().astype("i8")
    code = (np.minimum(x, y) << 32) + np.maximum(x, y)
    ids = np.argsort(code)
    a = code[ids]
    require(not (a[2:] == a[:-2]).any(), "nonmanifold")
    match = np.flatnonzero(a[1:] == a[:-1])
    i, j = ids[match], ids[match + 1]
    require(((x[i] == y[j]) & (x[j] == y[i])).all(), "orientation")
    ii = np.column_stack((i, j))
    border = ids[np.r_[True, a[1:] != a[:-1]] & np.r_[a[1:] != a[:-1], True]]
    points = m["xyz_vox"][np.stack((x[border], y[border]), axis=1)]
    _, keys = np.unique(points.reshape(-1, 3), axis=0, return_inverse=True)
    k = keys.reshape(-1, 2)
    packed = (np.min(k, 1) << 32) + np.max(k, 1)
    order = np.argsort(packed)
    b = packed[order]
    require(not (b[2:] == b[:-2]).any(), "nonunique boundary")
    match = np.flatnonzero(b[1:] == b[:-1])
    pairs = order[np.column_stack((match, match + 1))]
    require(
        np.array_equal(k[pairs[:, 0]], k[pairs[:, 1], ::-1]), "boundary orientation"
    )
    return ii, border[pairs], len(border) - 2 * len(pairs)


def separate(m, edge):
    f = edge // 3
    local = edge % 3
    a = m["uv_px"][f, local]
    b = m["uv_px"][f, (local + 1) % 3]
    return np.any(a[:, 0] != b[:, 1], 1) | np.any(b[:, 0] != a[:, 1], 1)


def report(engine, edge):
    f = edge // 3
    weights = np.zeros((*f.shape, 3))
    pos = edge % 3
    u = np.array([0.371, 0.629])
    np.put_along_axis(
        weights, pos[:, :, None], np.broadcast_to(u, f.shape)[:, :, None], axis=2
    )
    np.put_along_axis(
        weights,
        ((pos + 1) % 3)[:, :, None],
        np.broadcast_to(u[::-1], f.shape)[:, :, None],
        axis=2,
    )
    sample = engine.face(f, weights)
    require(np.array_equal(sample["xyz_vox"][:, 0], sample["xyz_vox"][:, 1]), "XYZ")
    return {"png": measure(sample["png_gray"]), "query": measure(sample["value"])}


def audit(tag, kind="band"):
    engine = SeamSampler.open(E / "ensemble" / tag, Path(f"{kind}-{tag}.npz"))
    m = engine.mesh
    ii, boundary, external = incidence(m)
    cuts = separate(m, ii)
    active = engine.patch["mark"][m["tri"]].any(1)
    near = active[ii // 3].any(1)
    owner = m["source_tile"][boundary // 3]
    old = owner[:, 0] == owner[:, 1]
    row = {
        "unpaired_exterior": external,
        "ordinary_near": report(engine, ii[near & ~cuts]),
        "chart_global": report(engine, ii[cuts]),
        "chart_near": report(engine, ii[cuts & near]),
        "old_boundary": report(engine, boundary[old]),
        "tile_edges": report(engine, boundary[~old]),
    }
    save(Path(f"adjacent-{kind}-{tag}.json"), row)
    print(
        tag,
        external,
        {
            k: (
                v["query"]["samples_per_side"],
                v["query"]["missing_either"],
                v["query"]["gap"].get("maximum"),
            )
            for k, v in row.items()
            if k != "unpaired_exterior"
        },
        flush=True,
    )


if __name__ == "__main__":
    for k in KEYS:
        audit(k)
