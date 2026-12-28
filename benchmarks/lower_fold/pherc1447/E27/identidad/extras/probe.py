"""Explore the E23 bright anchors in the original -90 band, outside both A surfaces."""

from pathlib import Path

import numpy as np
from edge import hits, npy_hash, sample
from local27 import BASE, digest, inputs, parent, read, require, save
from metrics import closest


def boundaries(p, t):
    edges = t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    key = edges.min(1).astype("i8") * len(p) + edges.max(1)
    order = np.argsort(key)
    key = key[order]
    keep = np.r_[True, key[1:] != key[:-1]] & np.r_[key[1:] != key[:-1], True]
    border = edges[order[keep]]
    xyz, idx = np.unique(p[border].reshape(-1, 3), axis=0, return_inverse=True)
    i, j = idx.reshape(-1, 2).T
    code = i * len(xyz) + j
    paired = np.isin(j * len(xyz) + i, code)
    return p[border[paired]], p[border[~paired]]


def nearest(q, edges):
    a, b = edges[:, 0], edges[:, 1]
    v = b - a
    size = (v * v).sum(1)
    require((size > 0).all(), "boundary lengths")
    out = []
    for s in range(0, len(q), 16):
        r = q[s : s + 16, None] - a
        t = np.clip((r * v).sum(-1) / size, 0, 1)
        out.extend(np.linalg.norm(r - t[:, :, None] * v, axis=-1).min(1))
    return np.array(out)


def root(q, direction, level, samples=385):
    sample_t = np.linspace(-12, 12, samples)
    vals = level(q[:, None] + sample_t[None, :, None] * direction[:, None])
    require(np.isfinite(vals).all(), "field support")
    change = np.diff((vals >= 0).astype(int), axis=1) != 0
    count = change.sum(1)
    i, j = np.nonzero(change)
    lo, hi = sample_t[j], sample_t[j + 1]
    left = vals[i, j] >= 0
    for _ in range(35):
        mid = (lo + hi) * 0.5
        mask = (level(q[i] + mid[:, None] * direction[i]) >= 0) == left
        lo, hi = np.where(mask, mid, lo), np.where(mask, hi, mid)
    cross = (lo + hi) * 0.5
    near = np.full(len(q), np.inf)
    np.minimum.at(near, i, abs(cross))
    result = np.full(len(q), np.nan)
    keep = abs(cross) == near[i]
    result[i[keep]] = cross[keep]
    return count, result


def quantile(z):
    return np.percentile(z, [0, 5, 50, 95, 100]).tolist() if len(z) else []


def run():
    folder = BASE / "identidad"
    file = folder / "anchors.npz"
    require(digest(file) == read(folder / "sources.json")["anchors"], "anchors")
    d = dict(np.load(file))
    use = (d["origin"] == 90) & (d["A"] > 2).all(1) & (np.rint(d["level"]) == -90)
    q = d["xyz"][use]
    require(len(q) == 384, "selection")
    block = parent((169, 9, 5), "AB")
    receipt = read(block / "done.json")
    field, ct = inputs(receipt, False), inputs(receipt)
    require(
        npy_hash(field) == receipt["field_sha256"]
        and npy_hash(ct) == receipt["ct_sha256"],
        "volumes",
    )
    axis = np.array(read(block / "turn_-090/config.json")["turn"]["umbilicus"]) / 8.64
    fo = (np.array(receipt["input_lo_zyx"]) * 2 + [0, 480, 0])[::-1]
    co = np.array(receipt["ct_lo_zyx"])[::-1]

    def level(xyz):
        x, y = (np.interp(xyz[..., 2], axis[:, 2], axis[:, j]) for j in (0, 1))
        angle = (np.arctan2(xyz[..., 1] - y, xyz[..., 0] - x) / (2 * np.pi)) % 1
        return sample(field, (xyz - fo) / 2) / 1.016 + angle + 90

    residual = level(q)
    require(np.max(abs(residual - d["level"][use] - 90)) < 1e-10, "winding")
    gradient = np.column_stack([(level(q + v) - level(q - v)) / 2 for v in np.eye(3)])
    norm = np.linalg.norm(gradient, axis=1)
    require((norm > 0).all(), "gradient")
    direction = gradient / norm[:, None]
    count, offset = root(q, direction, level)
    src = BASE / "ensemble/AB90"
    require(
        digest(src / "mesh.npz") == read(src / "report.json")["outputs"]["mesh.npz"],
        "surface",
    )
    z = np.load(src / "mesh.npz")
    p, t = z["xyz_vox"], z["tri"]
    distance, face = closest(p, t, q)
    require(np.max(abs(distance - d["A"][use, 0])) < 1e-8, "distance")
    paired, openedge = boundaries(p, t)
    dp, do = nearest(q, paired), nearest(q, openedge)
    result = hits(q, direction, p, t.astype("i8"))
    ok = np.isfinite(result).all(1)
    unique = ok & (np.abs(result[:, 1] - result[:, 0]) <= 1e-4)
    nearest_level = np.isfinite(offset)
    x = q[nearest_level] + offset[nearest_level, None] * direction[nearest_level]
    require(np.max(abs(level(x))) < 1e-7, "root precision")
    root_dist = np.full(len(q), np.nan)
    root_dist[nearest_level] = closest(p, t, x)[0]
    paired_unique = unique & (count == 1)
    hit_xyz = q[unique] + result[unique, 0, None] * direction[unique]
    direct_ct = sample(ct, hit_xyz - co)
    require(np.isfinite(direct_ct).all(), "CT")
    current_ct = np.full(len(q), np.nan)
    current_ct[unique] = direct_ct
    fn = abs(offset) <= 2
    metrics = {
        "n": len(q),
        "distance": quantile(distance),
        "A_beyond_3": int((distance > 3).sum()),
        "field_residual": quantile(residual),
        "abs_field_residual": quantile(abs(residual)),
        "gradient_norm": quantile(norm),
        "paired_halfedges": len(paired),
        "unpaired_halfedges": len(openedge),
        "paired_distance": quantile(dp),
        "unpaired_distance": quantile(do),
        "nearest_unpaired": int(np.isclose(distance, do, atol=1e-6, rtol=0).sum()),
        "nearest_paired": int(np.isclose(distance, dp, atol=1e-6, rtol=0).sum()),
        "ray_any": int(ok.sum()),
        "ray_unique": int(unique.sum()),
        "ray_multiple": int((ok & ~unique).sum()),
        "ray_miss": int((~ok).sum()),
        "ray_signed": quantile(result[unique, 0]),
        "ray_abs": quantile(abs(result[unique, 0])),
        "ray_hit_ct": quantile(direct_ct),
        "ray_anchor_ct": quantile(d["ct"][use][unique]),
        "ray_hit_bright": int((direct_ct >= 80).sum()),
        "root_count": np.bincount(count, minlength=2).tolist(),
        "root_miss": int((count == 0).sum()),
        "root_distance": quantile(abs(offset[nearest_level])),
        "root_to_A": quantile(root_dist[nearest_level]),
        "root_within_2": int(fn.sum()),
        "root_near_A": int((root_dist <= 2).sum()),
        "unique_both": int(paired_unique.sum()),
        "unique_delta": quantile(abs(offset[paired_unique] - result[paired_unique, 0])),
        "root_beyond_2_near_A": int(((abs(offset) > 2) & (root_dist <= 2)).sum()),
        "root_and_A_beyond_2": int((nearest_level & ~fn & ok).sum()),
    }
    np.savez_compressed(
        "profile.npz",
        anchor_row=np.flatnonzero(use),
        xyz=q,
        level_residual=residual,
        gradient=gradient,
        root_count=count,
        nearest_root_signed=offset,
        root_to_A=root_dist,
        ray=result,
        ct_hit=current_ct,
        nearest_face=face,
        nearest=distance,
        paired_distance=dp,
        unpaired_distance=do,
    )
    save(Path("probe.json"), metrics)
    print(metrics)


if __name__ == "__main__":
    run()
