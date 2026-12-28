"""Two-pass, area-weighted forward stretch in native 8.64-µm XYZ/UV units."""

import ctypes as ct
import json
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


def kernel():
    with TemporaryDirectory() as d:
        so = Path(d) / "grid.so"
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O3",
                "-shared",
                "-fPIC",
                "-ffp-contract=off",
                "-fno-math-errno",
                str(Path(__file__).with_name("grid_stats.cpp")),
                "-o",
                str(so),
            ],
            check=True,
        )
        lib = ct.CDLL(str(so))
    p, i = ct.c_void_p, ct.c_int
    lib.create_grid.restype = p
    lib.free_grid.argtypes = [p]
    lib.free_grid.restype = None
    lib.add_grid.argtypes = [p, i, i, i, p, p, p]
    lib.cuts_grid.argtypes = [p, i, p, p]
    lib.results_grid.argtypes = [p, p, p]
    lib.results_grid.restype = None
    return lib


class Reader:
    def __init__(self, path):
        a = np.load(path, "r")
        if not a.flags.c_contiguous:
            raise ValueError("Expected C layout")
        self.shape, self.offset, self.dtype = a.shape, a.offset, a.dtype
        self.path = path

    def rows(self, start, end, channels=0, plane=False):
        with self.path.open("rb") as f:

            def block(i, h, w, c=1):
                f.seek(self.offset + self.dtype.itemsize * (i * h + start) * w * c)
                return np.fromfile(f, dtype=self.dtype, count=(end - start) * w * c)

            if not channels:
                return block(0, *self.shape).reshape(end - start, -1)
            if self.shape[0] == channels:
                x = np.stack(
                    [block(i, *self.shape[1:]) for i in range(channels)]
                ).reshape(channels, end - start, -1)
            else:
                x = (
                    block(0, *self.shape)
                    .reshape(end - start, -1, channels)
                    .transpose(2, 0, 1)
                )
            return np.ascontiguousarray(
                x if plane else x.transpose(1, 2, 0), dtype="f4" if plane else "f8"
            )


def evaluate(folder, preview=None, uv_path=None, patch=None, side=64):
    folder = Path(folder)
    pos = Reader(folder / "pts.npy")
    mask = Reader(folder / "mask.npy")
    h, w = mask.shape
    if (
        mask.dtype not in [np.dtype("u1"), np.dtype(bool)]
        or pos.dtype != np.dtype("f4")
        or pos.shape not in [(3, h, w), (h, w, 3)]
    ):
        raise ValueError("Invalid native arrays")
    uv = Reader(Path(uv_path)) if uv_path else None
    if uv and uv.shape not in [(h, w, 2), (2, h, w)]:
        raise ValueError("Invalid UV")
    if preview:
        gray = Reader(folder / "gray.npy")
        if gray.shape != mask.shape or gray.dtype != np.dtype("u1") or side % 8:
            raise ValueError("Invalid preview input")
        image = np.zeros(((h + 7) // 8, (w + 7) // 8), "u1")
    if patch:
        with np.load(patch) as data:
            y, x, p = (data[k] for k in ["row", "col", "new_xyz"])
    lib = kernel()
    acc = lib.create_grid()
    if not acc:
        raise MemoryError()
    q = np.array([0.25, 0.50, 0.75, 0.9, 0.95, 0.99, 0.999, 0.9999])
    cuts = np.empty_like(q)
    pixels = 0
    try:
        for step in range(2):
            for first in range(0, h, side):
                last = min(first + side, h)
                start = max(0, first - 1)
                end = min(h, last + 1)
                m = mask.rows(start, end)
                if step == 0:
                    pixels += np.count_nonzero(m[first - start : last - start])
                    if preview:
                        block = gray.rows(first, last)
                        block = np.pad(block, ((0, (-len(block)) % 8), (0, (-w) % 8)))
                        image[first // 8 : (last + 7) // 8] = np.rint(
                            block.reshape(len(block) // 8, 8, -1, 8).mean(axis=(1, 3))
                        ).astype("u1")
                if first >= h - 1:
                    continue
                xyz = pos.rows(start, end, 3, True)
                if patch:
                    sel = (y >= start) & (y < end)
                    xyz[:, y[sel] - start, x[sel]] = p[sel].T
                tex = uv.rows(start, end, 2) if uv else None
                code = lib.add_grid(
                    acc,
                    w,
                    end - start,
                    first - start,
                    xyz.ctypes.data,
                    m.ctypes.data,
                    tex.ctypes.data if uv else None,
                )
                if code:
                    raise ValueError(
                        f"Bad face or refinement capacity at strip {first}: {code}"
                    )
            if lib.cuts_grid(acc, len(q), q.ctypes.data, cuts.ctypes.data):
                raise ValueError("No weighted quantile")
            print("pass", step + 1, folder.name, time.time(), flush=True)
            if preview and step == 0:
                Image.fromarray(image).save(preview)
        count = np.empty(8, "u8")
        state = np.empty(8, "f8")
        lib.results_grid(acc, count.ctypes.data, state.ctypes.data)
    finally:
        lib.free_grid(acc)
    cells, owned, flips, zeros, *above = count.tolist()
    area, peak, rms, mean, *mass = state.tolist()
    return {
        "shape": [h, w],
        "covered_pixels": int(pixels),
        "unique_cells": cells,
        "triangles": 2 * cells,
        "face_vertices": owned,
        "non_face_pixels": int(pixels) - owned,
        "flips": flips,
        "collapsed_uv": zeros,
        "area_voxel2": area,
        "area_um2": area * 8.64**2,
        "max_error": peak,
        "area_rms_error": rms,
        "area_mean_error": mean,
        "weighted_quantiles": dict(
            zip(
                ["p25", "p50", "p75", "p90", "p95", "p99", "p999", "p9999"],
                cuts.tolist(),
                strict=True,
            )
        ),
        "area_fraction_above": dict(zip(["1%", "5%", "10%", "20%"], mass, strict=True)),
        "triangles_above": dict(zip(["1%", "5%", "10%", "20%"], above, strict=True)),
    }


if __name__ == "__main__":
    start = time.monotonic()
    dest = Path(sys.argv[2])
    result = evaluate(sys.argv[1], dest.with_suffix(".png"), *sys.argv[3:])
    result["seconds"] = time.monotonic() - start
    print(result, flush=True)
    dest.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False))
