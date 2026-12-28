"""Compare independent halo surfaces at the exact X=3072 plane. No welding."""

import sys
from pathlib import Path

import numpy as np

from campaign import block, read, require, save


def sections(path, n):
    folder = path / f"turn_{-n:04d}" / "sheet"
    xyz = np.load(folder / "xyz.npy").astype(float) / 8.64
    m = np.load(folder / "mask.npy").astype(bool)
    mask = m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:] & m[1:, 1:]
    y, x = np.nonzero(mask)
    a, b, c, d = xyz[y, x], xyz[y, x + 1], xyz[y + 1, x], xyz[y + 1, x + 1]
    t = np.vstack((np.stack((a, b, c), 1), np.stack((d, c, b), 1)))
    delta = t[:, :, 0] - 3072
    crosses = (delta < 0) != (np.roll(delta, -1, axis=1) < 0)
    i, j = np.nonzero(crosses)
    k = (j + 1) % 3
    f = delta[i, j] / (delta[i, j] - delta[i, k])
    segments = (t[i, j] + f[:, None] * (t[i, k] - t[i, j])).reshape(-1, 2, 3)
    return segments[np.linalg.norm(segments[:, 0] - segments[:, 1], axis=1) > 1e-8]


def compare(src, dst):
    center = src.mean(1)
    keep = (
        (center[:, 1] >= 4576)
        & (center[:, 1] < 5088)
        & (center[:, 2] >= 21504)
        & (center[:, 2] < 21632)
    )
    x = center[keep]
    lengths = np.linalg.norm(src[keep, 1] - src[keep, 0], axis=1)
    diff = dst[:, 1] - dst[:, 0]
    dist = []
    for i in range(0, len(x), 128):
        v = x[i : i + 128, None] - dst[None, :, 0]
        w = np.clip(np.einsum("ijk,jk->ij", v, diff) / (diff**2).sum(1), 0, 1)
        dist.extend(np.linalg.norm(v - w[..., None] * diff, axis=2).min(1))
    require(len(dist) > 0, "empty section")
    order = np.argsort(dist)
    weighted = np.cumsum(lengths[order])
    quant = np.asarray(dist)[
        order[np.searchsorted(weighted, weighted[-1] * np.array([0.5, 0.95, 1.0]))]
    ]
    return {
        "segments": len(dist),
        "length_um": float(lengths.sum() * 8.64),
        "distance_vox": quant.tolist(),
        "length_above_1vox_um": float(lengths[np.array(dist) > 1].sum() * 8.64),
    }


def main(root):
    result = {}
    for g in ("AB", "CD"):
        for n in (90, 91):
            curves = []
            for x in (5, 6):
                name = block((168, 8, x))
                path = root / "pilot" / name / g / name
                d = read(path / "done.json")
                require(
                    d["core_start_zyx"] == [10752, 2048, 256 * x], "unexpected core"
                )
                curves.append(sections(path, n))
            result[g + str(n)] = [compare(*curves), compare(*reversed(curves))]
    save(root / "sections.json", result)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
