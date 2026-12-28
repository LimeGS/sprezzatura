"""Transport native CT samples. Recheck output addresses from the exported OBJ."""

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from local27 import require, save


def determinant(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def grid(tri):
    lo = np.ceil(tri.min(1) - 1e-10).astype("i4")
    hi = np.floor(tri.max(1) + 1e-10).astype("i4")
    dims = np.maximum(hi - lo + 1, 0)
    counts = dims.prod(1)
    require(counts.sum() < 20000000, "raster bounds")
    face = np.repeat(np.arange(len(tri), dtype="i4"), counts)
    index = np.arange(len(face)) - np.repeat(counts.cumsum() - counts, counts)
    xy = lo[face] + np.column_stack((index % dims[face, 0], index // dims[face, 0]))
    a = tri[:, 0]
    e, f = tri[:, 1] - a, tri[:, 2] - a
    delta = xy - a[face]
    den = determinant(e, f)[face]
    require((np.abs(den) > 1e-14).all(), "degenerate raster")
    u = determinant(delta, f[face]) / den
    v = determinant(e[face], delta) / den
    w = np.column_stack((1 - u - v, u, v))
    ok = (w >= -1e-9).all(1)
    return xy[ok], face[ok], w[ok]


def address(xy, size):
    require(((xy >= 0) & (xy < size)).all(), "invalid raster address")
    return xy[:, 1] * size[0] + xy[:, 0]


def summary(px, xyz, size):
    first = np.full(np.prod(size), len(px), int)
    np.minimum.at(first, px, np.arange(len(px)))
    errors = np.linalg.norm(xyz - xyz[first[px]], axis=1)
    span = np.zeros_like(first, dtype=float)
    np.maximum.at(span, px, errors)
    return first, {
        "occupied": int((first < len(px)).sum()),
        "multiple_1e6": int((span > 1e-6).sum()),
        "multiple_2vox": int((span > 2).sum()),
        "max_span_vox": float(span.max()),
    }


def independent(vol, local, values):
    k = np.random.default_rng(1447).choice(
        len(values), min(4096, len(values)), replace=False
    )
    q = local[k, ::-1]
    lo = np.floor(q).astype(int)
    f = q - lo
    require((lo >= 0).all() and ((lo + 1) < vol.shape).all(), "CT support")
    avg = sum(
        vol[tuple((lo + idx).T)].astype(float)
        * np.prod(np.where(idx, f, 1 - f), axis=1)
        for idx in np.ndindex(2, 2, 2)
    )
    error = float(np.abs(avg - values[k]).max())
    require(error < 1e-6, "independent CT")
    return error


def image(size, first, gray):
    out = np.zeros((len(first), 2), "u1")
    valid = first < len(gray)
    out[valid, 0] = gray[first[valid]]
    out[valid, 1] = 255
    return Image.fromarray(out.reshape(size[1], size[0], 2))


def render(out, tri, p, t, labels, offset, size, exported, source_size, vol, co):
    xy, face, w = grid(tri)
    target = xy + offset[labels[face]]
    actual, fi, wt = grid(exported * size - 0.5)
    require(
        np.array_equal(fi, face) and np.array_equal(actual, target),
        "round-trip coverage",
    )
    xyz = (w[:, :, None] * p[t[face]]).sum(1) / 8.64
    again = (wt[:, :, None] * p[t[face]]).sum(1) / 8.64
    max_delta = float(np.linalg.norm(xyz - again, axis=1).max())
    require(max_delta < 1e-6, "round-trip XYZ")
    src = address(xy, source_size)
    dest = address(target, size)
    first, old = summary(src, xyz, source_size)
    after, new = summary(dest, xyz, size)
    require(not new["multiple_1e6"] and new["occupied"] >= old["occupied"], "multi-hit")
    local = xyz - co
    values = map_coordinates(vol, local[:, ::-1].T, order=1, output="d", cval=np.nan)
    require(np.isfinite(values).all(), "CT not finite")
    error = independent(vol, local, values)
    gray = np.rint(values).clip(0, 255).astype("u1")
    image(source_size, first, gray).save(out / "antes.png")
    packed = image(size, after, gray)
    packed.save(out / "CT0.png")
    packed.transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(out / "material.png")
    pixels = np.asarray(Image.open(out / "CT0.png")).reshape(-1, 2)[dest]
    require(
        np.all(pixels[:, 1] == 255) and np.array_equal(pixels[:, 0], gray),
        "CT sample loss",
    )
    if out.name == "b_0169_0009_0005-CD-90":
        take = np.flatnonzero((xy[:, 1] == 81) & np.isin(xy[:, 0], [133, 134]))
        require({118137, 118138, 54606}.issubset(set(face[take])), "E26 witness")
        require(labels[118138] == labels[118137] != labels[54606], "E26 bridge")
        save(
            out / "witness.json",
            [
                {
                    "before": xy[i].tolist(),
                    "after": target[i].tolist(),
                    "xyz": xyz[i].tolist(),
                    "face": int(face[i]),
                    "chart": int(labels[face[i]]),
                    "ct": float(values[i]),
                }
                for i in take
            ],
        )
    return {
        "samples": len(face),
        "unsampled_faces": len(t) - len(np.unique(face)),
        "before": old,
        "after": new,
        "max_ct_error": error,
        "max_roundtrip_vox": max_delta,
    }
