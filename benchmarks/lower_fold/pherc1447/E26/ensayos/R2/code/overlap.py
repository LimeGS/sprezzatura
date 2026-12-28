"""Independent OBJ UV preimages per raster pixel. Preserve all hits, including hidden UV layers."""

import sys
from pathlib import Path

import numpy as np

from campaign import block, require, save
from stages import obj

root = Path(__file__).resolve().parents[1]
b = block((169, 9, 5))


def mapping(folder):
    p, t = obj(folder)
    uv = np.array(
        [
            s.split()[1:3]
            for s in (folder / "sheet/mesh.obj").read_text().splitlines()
            if s.startswith("vt ")
        ],
        float,
    )
    uv = (uv - uv.min(0)) / 8.64
    xy = uv[t]
    lo = np.ceil(xy.min(1) - 1e-10).astype(int)
    hi = np.floor(xy.max(1) + 1e-10).astype(int)
    dims = np.maximum(hi - lo + 1, 0)
    H, W = np.load(folder / "sheet/mask.npy").shape
    require((H, W) == tuple(np.ceil(uv.max(0)).astype(int)[::-1] + 1), "shape")
    counts = dims.prod(1)
    idx = np.repeat(np.arange(len(t)), counts)
    index = np.arange(len(idx)) - np.repeat(counts.cumsum() - counts, counts)
    q = lo[idx] + np.column_stack((index % dims[idx, 0], index // dims[idx, 0]))
    a = xy[:, 0]
    e, f = xy[:, 1] - a, xy[:, 2] - a

    def det(x, y):
        return x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]

    delta = q - a[idx]
    den = det(e, f)[idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = det(delta, f[idx]) / den
        v = det(e[idx], delta) / den
    w = np.column_stack((1 - u - v, u, v))
    ok = (w >= -1e-9).all(1) & (np.abs(den) > 1e-14)
    px = q[ok, 1] * W + q[ok, 0]
    x = (w[ok, :, None] * p[t[idx[ok]]]).sum(1)
    first = np.full(H * W, len(x), int)
    np.minimum.at(first, px, np.arange(len(x)))
    distance = np.linalg.norm(x - x[first[px]], axis=1)
    span = np.zeros(H * W)
    np.maximum.at(span, px, distance)
    return span, px, x, idx[ok], first


def test(tag):
    path = (
        root.parent / "merged/pilot" / b / tag / b
        if tag in ("AB", "CD")
        else root / tag / b
    )
    folder = path / "turn_-090"
    span, px, x, face, first = mapping(folder)
    xyz = np.load(folder / "sheet/xyz.npy").reshape(-1, 3) / 8.64
    y, z = np.nonzero(np.load(folder / "owned.npy"))
    W = np.load(folder / "sheet/mask.npy").shape[1]
    a = y * W + z
    tri = np.vstack(
        (np.stack([a, a + 1, a + W], 1), np.stack([a + W + 1, a + W, a + 1], 1))
    )
    used = np.unique(tri)
    require((first[used] < len(x)).all(), "unmapped")
    mismatch = np.linalg.norm(x[first[used]] - xyz[used], axis=1)
    bridge = np.load(root / f"bridges-{tag}.npz")
    hit = tri[bridge["ids"][:, 0]]
    size = span[hit].max(1)
    result = {
        "owned_pixels": len(used),
        "over2": int((span[used] > 2).sum()),
        "max_span": float(span[used].max()),
        "max_first_offset": float(mismatch.max()),
        "first_p95": float(np.percentile(mismatch, 95)),
        "pairs": len(size),
        "pairs_with_multiple_preimages": {
            str(k): int((size > k).sum()) for k in (2, 16, 64)
        },
    }
    mask = np.isin(px, used) & (span[px] > 2)
    np.savez_compressed(
        root / f"overlap-{tag}.npz",
        pixel=px[mask],
        source_face=face[mask],
        xyz_vox=x[mask],
        bridge_tri=hit,
        shape=np.array([len(xyz) // W, W]),
    )
    save(root / f"overlap-{tag}.json", result)
    print(tag, result, flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        test(tag)
