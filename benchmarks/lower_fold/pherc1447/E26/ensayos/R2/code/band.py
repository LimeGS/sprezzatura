"""Normals, orientation, edge incidence and area-weighted distortion in a ±8 voxel band."""

import numpy as np

from campaign import block, read, save
from join import PITCH, root
from metrics import closest, geom
from stretch import describe


def original(path, n):
    path = path / f"turn_-0{n}"
    from charts import Atlas

    atlas = Atlas(path / "atlas.npz")
    idx, uv, t, _ = atlas.expand()
    p = np.load(path / "sheet/xyz.npy").reshape(-1, 3).astype(float) / PITCH
    grid = np.c_[idx % atlas.shape[1], idx // atlas.shape[1]] * PITCH
    ids, inv = np.unique(idx[t].ravel(), return_inverse=True)
    return p[ids], inv.reshape(-1, 3), grid[t], uv[t]


def stats(p, t, grid, uv):
    center, area, normal = geom(p, t)
    use = np.abs(center[:, 0] - 3072) <= 8
    a, b, c = p[t[use]].transpose(1, 0, 2) * PITCH
    x = b - a
    y = c - a
    length = np.linalg.norm(x, axis=1)
    basis = np.zeros((len(x), 2, 2))
    basis[:, 0, 0] = length
    basis[:, 0, 1] = (x * y).sum(1) / length
    basis[:, 1, 1] = np.linalg.norm(np.cross(x, y), axis=1) / length
    inv = np.linalg.inv(basis)
    row = {"faces": len(x), "area_mm2": float(area[use].sum() * PITCH**2 / 1e6)}
    for k, v in zip(("native", "E21"), (grid, uv)):
        plane = v[use]
        jac = (plane[:, 1:] - plane[:, :1]).transpose(0, 2, 1) @ inv
        errors = np.abs(np.linalg.svd(jac, compute_uv=False) - 1).max(1)
        row[k] = describe(errors, area[use])
    # Include neighbors across the band boundary for edge incidences.
    cross = np.abs(p[t, 0] - 3072).min(1) <= 8
    eg = t[cross][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    key = np.sort(eg, 1)
    pairs, inv, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    sign = np.bincount(inv.ravel(), weights=np.where(eg[:, 0] < eg[:, 1], 1, -1))
    inside = (np.abs(p[pairs, 0] - 3072) <= 8).all(1)
    row.update(
        nonmanifold=int(((count > 2) & inside).sum()),
        unpaired=int(((count == 1) & inside).sum()),
        inconsistent=int(((count == 2) & inside & (sign != 0)).sum()),
    )
    return row, (center[use], normal[use], normal)


def compare(a, b):
    _, (center, n, _) = a
    (points, t), (_, (_, _, normals)) = b
    _, face = closest(points, t, center)
    angle = np.degrees(np.arccos(np.clip((n * normals[face]).sum(1), -1, 1)))
    return {
        "p95_deg": float(np.percentile(angle, 95)),
        "max_deg": float(angle.max()),
        "reversed": int((angle >= 90).sum()),
    }


def run(tag):
    g, n = tag[:2], int(tag[2:])
    old = []
    for col in (5, 6):
        name = block((168, 8, col))
        old.append(original(root.parent / "merged/pilot" / name / g / name, n))
    p, t, a, b = old[0]
    q, u, c, d = old[1]
    old = (
        np.vstack((p, q)),
        np.vstack((t, u + len(p))),
        np.vstack((a, c)),
        np.vstack((b, d)),
    )
    with np.load(root / f"join-{tag}.npz") as z:
        new = tuple(z[k] for k in ("xyz_vox", "tri", "uv_native_um", "uv_e21_um"))
    one, two = stats(*old), stats(*new)
    r = read(root / f"join-{tag}.json")
    good = not (
        two[0]["nonmanifold"]
        or two[0]["inconsistent"]
        or r["after"]
        or r["self_joint"]
        or r["old_to_joint"]["lost_mm2"]
        or r["joint_to_old"]["lost_mm2"]
        or read(root / f"between-{g}.json")["pairs"]
    )
    row = {
        "old": one[0],
        "joint": two[0],
        "old_to_joint": compare(one, (new[:2], two)),
        "joint_to_old": compare(two, (old[:2], one)),
        "local_checks": good,
    }
    print(tag, good, row["old_to_joint"], row["joint_to_old"], flush=True)
    save(root / f"band-{tag}.json", row)


if __name__ == "__main__":
    for tag in ("AB90", "AB91", "CD90", "CD91"):
        run(tag)
