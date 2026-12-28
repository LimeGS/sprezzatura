"""Disjoint rigid placement, full-resolution CT and compact input-space support."""

import ctypes as C
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

import flat as f


def project(uv, mask, g, labels, rot, gap=36):
    h, w = mask.shape
    if (
        gap < 0
        or labels.dtype.kind not in "iu"
        or labels.min() < 0
        or labels.max() >= len(rot)
        or not np.isfinite(rot).all()
    ):
        raise ValueError("Invalid chart placement")
    inputs = [
        np.ascontiguousarray(v, dtype=kind)
        for v, kind in [(mask, "u1"), (g, "u1"), (uv, "f8"), (labels, "u1")]
    ]
    if [v.shape for v in inputs] != [(h, w), (h, w), (h, w, 2), (h, w)] or len(
        rot
    ) not in (1, 3):
        raise ValueError("Need one or three charts on the complete grid")
    with tempfile.TemporaryDirectory() as td:
        binpath = Path(td) / "raster.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-ffp-contract=off",
                "-std=c++20",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("raster.cpp")),
                "-o",
                str(binpath),
            ],
            check=True,
        )
        op = C.CDLL(str(binpath)).raster
        op.argtypes = (
            [C.c_int] * 2 + [C.c_void_p] * 6 + [C.c_int] * 2 + [C.c_void_p] * 2
        )
        op.restype = C.c_int
    transform = np.column_stack((np.cos(rot), np.sin(rot), np.zeros((len(rot), 2))))
    bounds = np.tile(np.array([np.inf, np.inf, -np.inf, -np.inf]), (len(rot), 1))
    args = [h, w] + [a.ctypes.data for a in inputs + [transform, bounds]]
    if op(*args, 0, 0, None, None) or not np.isfinite(bounds).all():
        raise ValueError("Empty chart")
    dims = np.ceil(bounds[:, 2:] - bounds[:, :2]).astype(int) + 2
    if len(rot) == 1:
        width, height = dims[0]
        dest = np.zeros((1, 2))
    else:
        width = max(dims[0, 0], dims[1, 0] + gap + dims[2, 0])
        height = dims[0, 1] + gap + max(dims[1:, 1])
        left = (width - dims[1, 0] - gap - dims[2, 0]) // 2
        dest = np.array(
            [
                [(width - dims[0, 0]) // 2, 0],
                [left, dims[0, 1] + gap],
                [left + dims[1, 0] + gap, dims[0, 1] + gap],
            ]
        )
    transform[:, 2:] = dest + 1 - bounds[:, :2]
    b = bounds + np.tile(transform[:, 2:], (1, 2))
    if len(rot) > 1 and not (
        b[0, 3] + gap <= min(b[1:, 1]) and b[1, 2] + gap <= b[2, 0]
    ):
        raise ValueError("Chart overlap")
    image = np.zeros((height, width), "u1")
    counts = np.zeros(2, dtype="u8")
    if op(*args, int(height), int(width), image.ctypes.data, counts.ctypes.data):
        raise ValueError("Clipped or inverted face")
    return image, {
        "chart_transform": transform.tolist(),
        "bounds": b.tolist(),
        "triangles": int(counts[0]),
        "triangles_with_integer_sample": int(counts[1]),
        "shape": list(image.shape),
    }


def render(base, out, n):
    xyz, mask, g = f.source(base, n)
    geom = np.load(out / f"guided{n}.npz")
    rot = geom["rot"]
    ids = geom["ids"]
    labels = np.repeat(np.repeat(ids, f.S, axis=0), f.S, axis=1)[
        : mask.shape[0], : mask.shape[1]
    ]
    uv = np.load(out / f"native{n}.npy", "r")
    patch = np.load(out / f"accepted{n}.npz")
    y = patch["row"] - f.Y0
    x = patch["col"]
    if not np.array_equal(xyz[y, x], patch["old_xyz"]):
        raise ValueError("Wrong grid")
    level = np.clip(np.rint((patch["before"] - 20) * (255 / 155)), 0, 255)
    if len(level) and np.max(abs(g[y, x] - level)) > 1:
        raise ValueError("CT transfer mismatch")
    after = g.copy()
    after[y, x] = np.clip(np.rint((patch["after"] - 20) * (255 / 155)), 0, 255)
    # Separate visual control with the same XYZ, CT, and UV, without cuts.
    single, control = project(uv, mask, after, np.zeros(mask.shape, "u1"), np.zeros(1))
    Image.fromarray(single).save(out / f"continuous{n}.png", compress_level=2)
    del single
    im, stats = project(uv, mask, after, labels, rot)
    stats["continuous"] = control
    measured = json.loads((out / f"combined{n}.json").read_text())["whole_lower"]
    if measured["triangles"] != stats["triangles"]:
        raise ValueError("Lost faces")
    (out / f"render{n}.json").write_text(json.dumps(stats, indent=2))
    Image.fromarray(im).save(out / f"after{n}.png", compress_level=2)
    quad = mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:] & mask[1:, 1:]
    support = np.zeros_like(mask)
    for dy, dx in np.ndindex(2, 2):
        support[dy : dy + len(quad), dx : dx + quad.shape[1]] |= quad
    assert int((support > 0).sum()) == measured["covered_vertices"]
    before = np.where(support, g, 0).astype("u1")
    Image.fromarray(before).save(out / f"before{n}.png", compress_level=2)
    print(n, stats, flush=True)


if __name__ == "__main__":
    import sys

    for n in (90, 91):
        render(Path(sys.argv[1]), Path(sys.argv[2]), n)
