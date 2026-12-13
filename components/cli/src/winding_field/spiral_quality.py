"""Evaluate per-turn continuity, orientation and inter-turn gaps."""

import json
from pathlib import Path

import numpy as np
from scipy import ndimage


from .spiral_orientation import (
    GridLayout,
)

from .spiral_cut import centre_xy as _centre


def turn_qc(xyz, valid, recipe, rows_origin, *, recovered=None):
    """Geometric QC of one stitched turn (world units in, micrometres out)."""
    um = recipe["geometry"]["voxel_um"]
    nth = recipe["nth"]
    dz = rows_origin[1]
    labels, pieces = ndimage.label(valid, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())[1:]
    cx, cy = _centre(recipe["umbilicus"], np.where(valid, xyz[..., 2], 0.0))
    radius = np.hypot(xyz[..., 0] - cx, xyz[..., 1] - cy)
    # A turn is open: its last column continues on another turn, not its own first column.
    col = np.linalg.norm(xyz[:, 1:] - xyz[:, :-1], axis=-1)
    col_ok = valid[:, :-1] & valid[:, 1:]
    arc = 2 * np.pi * radius / nth
    stretch_theta = (col / np.maximum(arc[:, :-1], 1e-12))[col_ok]
    row = np.linalg.norm(xyz[1:] - xyz[:-1], axis=-1)
    row_ok = valid[1:] & valid[:-1]
    stretch_z = (row / dz)[row_ok]
    quad = row_ok[:, :-1] & row_ok[:, 1:] & col_ok[:-1]
    tu = (xyz[:-1, 1:] - xyz[:-1, :-1])[quad]
    tv = (xyz[1:, :-1] - xyz[:-1, :-1])[quad]
    rad = np.stack([xyz[:-1, :-1, 0] - cx[:-1, :-1], xyz[:-1, :-1, 1] - cy[:-1, :-1]], -1)[quad]
    flipped = (
        (np.einsum("ij,ij->i", np.cross(tu, tv)[:, :2], rad) < 0).mean() if quad.any() else 0.0
    )
    share = valid.mean(1)
    empty_interior = int(((share[1:-1] < 0.02) & (share[:-2] > 0.2) & (share[2:] > 0.2)).sum())

    def pct(a, q):
        return np.percentile(a, q).round(3).tolist() if len(a) else None

    def radius_p50(mask):
        return round(float(np.median(radius[mask])) * um, 1) if mask.any() else None

    median_radius = radius_p50(valid)
    return dict(
        fill=round(float(valid.mean()), 4),
        pieces=int(pieces),
        largest_piece_share=round(float(sizes.max() / valid.sum()), 4) if pieces else 0.0,
        radius_um_p50=median_radius,
        pre_recovery_radius_um_p50=median_radius
        if recovered is None
        else radius_p50(valid & ~recovered),
        stretch_theta_p50_p99=pct(stretch_theta, [50, 99]),
        stretch_z_p50_p99=pct(stretch_z, [50, 99]),
        degenerate_edge_share=round(
            float(
                (
                    int((stretch_theta > 5).sum())
                    + int((stretch_z > 5).sum())
                    + int((stretch_theta < 0.2).sum())
                    + int((stretch_z < 0.2).sum())
                )
                / (len(stretch_theta) + len(stretch_z))
            ),
            5,
        )
        if len(stretch_theta) + len(stretch_z)
        else None,
        flipped_quad_share=round(float(flipped), 5),
        empty_interior_rows=empty_interior,
    )


def _pair_gap(output, recipe, k, um):
    """Radial gap turn k -> k+1 on shared grid nodes (micrometres); crossings = gap <= 0."""
    import tifffile

    a, b = (Path(output) / "turns" / f"turn_{j}" for j in (k, k + 1))
    if not (a.exists() and b.exists()):
        return None
    meta_a = json.loads((a / "meta.json").read_text())
    meta_b = json.loads((b / "meta.json").read_text())
    ma, mb = meta_a["grid"]["rows"], meta_b["grid"]["rows"]
    lo, hi = max(ma[0], mb[0]), min(ma[1], mb[1])
    if lo >= hi:
        return None
    out_um = float(recipe["output_voxel_um"])
    origin_um = np.asarray(recipe.get("output_origin_xyz_um", [0.0, 0.0, 0.0]), float)

    def radius(p, meta_p):
        rows = meta_p["grid"]["rows"]
        layout = GridLayout.from_metadata(meta_p)
        sl = slice(lo - rows[0], hi - rows[0])
        x, y, z = (
            layout.apply(tifffile.imread(p / f"{n}.tif"))[sl].astype(np.float64) for n in "xyz"
        )
        mask_path = p / "mask.tif"
        if mask_path.is_file():
            ok = layout.apply(tifffile.imread(mask_path))[sl] != 0
        else:
            ok = (x >= 0) & (y >= 0) & (z >= 0)
        wx = (x * out_um + origin_um[0]) / um
        wy = (y * out_um + origin_um[1]) / um
        wz = (z * out_um + origin_um[2]) / um
        cx, cy = _centre(recipe["umbilicus"], wz)
        return np.hypot(wx - cx, wy - cy), ok

    ra, oa = radius(a, meta_a)
    rb, ob = radius(b, meta_b)
    both = oa & ob
    if not both.any():
        return None
    gap = (rb - ra)[both] * um
    # Signed: positive when W grows outward. A crossing is a node whose gap has the
    # opposite sign to the median gap (or is zero).
    sign = np.sign(np.median(gap)) or 1.0
    return dict(
        turns=[k, k + 1],
        nodes=int(both.sum()),
        gap_um_p10_p50_p90=np.percentile(gap, [10, 50, 90]).round(1).tolist(),
        crossing_share=round(float((gap * sign <= 0).mean()), 5),
    )
