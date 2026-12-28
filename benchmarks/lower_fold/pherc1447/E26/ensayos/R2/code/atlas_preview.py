"""Rasterize isolated strips using the original CT intensities at their vertices."""

import numpy as np
from PIL import Image


def raster(uv, faces, ct):
    lo = np.floor(uv.min(0))
    uv = uv - lo
    w, h = np.ceil(uv.max(0)).astype(int) + 1
    if w * h > 16_000_000:
        raise ValueError("chart preview too large")
    gray = np.zeros((h, w), "f4")
    valid = np.zeros_like(gray, bool)
    # Bound work by triangle count and local box dimensions.
    for start in range(0, len(faces), 8192):
        ids = faces[start : start + 8192]
        points = uv[ids]
        origin = np.ceil(points.min(1)).astype(int)
        extent = np.floor(points.max(1)).astype(int) - origin + 1
        a, b, c = points.transpose(1, 0, 2)
        inv = np.linalg.inv(np.stack((b - a, c - a), axis=2))
        for u, v in np.ndindex(*extent.max(0)):
            i = np.flatnonzero((extent[:, 0] > u) & (extent[:, 1] > v))
            xy = origin[i] + [u, v]
            weights = np.einsum("ijk,ik->ij", inv[i], xy - a[i])
            weights = np.column_stack((1 - weights.sum(1), weights))
            use = (weights >= -1e-8).all(1)
            x, y = xy[use].T
            gray[y, x] = (ct[ids[i[use]]] * weights[use]).sum(1)
            valid[y, x] = True
    return gray, valid, lo


def preview(path, output):
    from charts import Atlas

    atlas = Atlas(path)
    if atlas.pitch != 8.64:
        raise ValueError("wrong CT pitch")
    # Longest strips only. Keep an explicit lookup table and transparent gutters.
    indices = np.argsort(-atlas.segments[:, 3].astype(int), kind="stable")[:24]
    strips = []
    for i in indices:
        _, faces, uv, ct = atlas.chart(i)
        gray, valid, origin = raster(uv.astype(float) / atlas.pitch, faces, ct)
        strips.append((int(i), gray, valid, origin))
    width = max(g.shape[1] for _, g, _, _ in strips)
    height = sum(g.shape[0] + 3 for _, g, _, _ in strips)
    if width * height > 64_000_000:
        raise ValueError("preview too large")
    out = np.zeros((height, width, 2), "u1")
    y = 0
    rows = []
    for i, g, m, lo in strips:
        h, w = g.shape
        out[y : y + h, :w, 0] = np.rint(g).clip(0, 255)
        out[y : y + h, :w, 1] = m * 255
        rows.append(
            {
                "chart": i,
                "row": y,
                "size": [w, h],
                "origin_uv_px": lo.tolist(),
                "samples": int(m.sum()),
            }
        )
        y += h + 3
    Image.fromarray(out).save(output)
    return rows
