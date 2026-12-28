"""Assemble both archived PHerc1447 TIFXYZ grids in a new BASE directory.

BACKUP contains sheets/turn_-090 and sheets/turn_-091. Preserve absolute
source row numbers, XYZ in CT voxels and the archived zero-depth mask.
gray.npy is the 20..175 display transfer, not raw CT.
"""

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.lib.format import open_memmap
from PIL import Image


def manifest(folder: Path) -> dict:
    info = json.loads((folder / "SHEET-EXTRACT.json").read_text())
    if (
        info["schema"] != "sprezzatura-sheet-extract-v1"
        or info["status"] != "COMPLETE"
        or info["frame"] != "PHerc1447/20250521151220"
        or info["pitch_um"] != 8.64
        or info["partial_mesh"]
    ):
        raise ValueError(f"Incompatible sheet manifest in {folder}")
    h, w = info["grid_shape"]
    boxes = {}
    area = 0
    for tile in info["tiles"]:
        name = tile["name"]
        y, end_y = tile["row_range"]
        x, end_x = tile["col_range"]
        if (
            not re.fullmatch(r"tile_[0-9]{4}_[0-9]{4}", name)
            or name in boxes
            or not (0 <= y < end_y <= h and 0 <= x < end_x <= w)
        ):
            raise ValueError(f"Invalid tile {name} in {folder}")
        for top, bottom, left, right in boxes.values():
            if y < bottom and end_y > top and x < right and end_x > left:
                raise ValueError(f"Overlapping tile {name} in {folder}")
        boxes[name] = y, end_y, x, end_x
        area += (end_y - y) * (end_x - x)
    if area != h * w or not 0 < info["covered_pixels"] <= area:
        raise ValueError(f"Incomplete sheet grid in {folder}")
    return info


def read(path: Path, shape: tuple[int, int], mode: str) -> np.ndarray:
    with Image.open(path) as im:
        if im.size != shape[::-1] or im.mode != mode or im.n_frames != 1:
            raise ValueError(f"Unexpected tile dimensions or data type in {path}")
        return np.asarray(im)


def stitch(folder: Path, dest: Path) -> None:
    info = manifest(folder)
    h, w = info["grid_shape"]
    dest.mkdir()
    xyz = open_memmap(dest / "pts.npy", mode="w+", dtype="f4", shape=(3, h, w))
    mask = open_memmap(dest / "mask.npy", mode="w+", dtype="u1", shape=(h, w))
    gray = open_memmap(dest / "gray.npy", mode="w+", dtype="u1", shape=(h, w))
    covered = 0
    for tile in info["tiles"]:
        root = folder / "tiles" / tile["name"] / "tifxyz"
        meta = json.loads((root / "meta.json").read_text())
        y, end_y = tile["row_range"]
        x, end_x = tile["col_range"]
        shape = (end_y - y, end_x - x)
        if (
            meta["schema"] != "sprezzatura-tifxyz-v1"
            or meta["axis_order"] != "XYZ"
            or meta["dtype"] != "float32"
            or meta["voxel_um"] != 8.64
            or meta["output_origin_xyz_um"] != [0, 0, 0]
            or meta["ct_origin_xyz_um"] != [0, 0, 0]
            or meta["ct_spacing_xyz_um"] != [8.64] * 3
            or meta["depth_offsets_um"] != [0]
            or meta["shape_yx"] != list(shape)
        ):
            raise ValueError(f"Incompatible tile metadata in {root}")
        valid = read(root / "mask.tif", shape, "L") > 0
        count = int(valid.sum())
        if (
            not np.array_equal(
                valid, read(root / "layers/0000-mask.tif", shape, "L") > 0
            )
            or meta["geometry_pixels"] != count
            or meta["ct_pixels"] != [count]
        ):
            raise ValueError(f"Geometry and CT support disagree in {root}")
        mask[y:end_y, x:end_x] = valid
        for axis, file in enumerate(("x.tif", "y.tif", "z.tif", "layers/0000.tif")):
            data = read(root / file, shape, "F")
            if data.dtype != np.float32 or (valid & ~np.isfinite(data)).any():
                raise ValueError(f"Invalid samples in {root / file}")
            if axis < 3:
                xyz[axis, y:end_y, x:end_x] = data
            else:
                for i in range(0, len(valid), 512):
                    j = min(len(valid), i + 512)
                    level = np.rint((data[i:j] - 20) * (255 / 155)).clip(0, 255)
                    gray[y + i : y + j, x:end_x] = np.where(valid[i:j], level, 0)
            del data
        covered += count
        print(folder.name, tile["name"], count, flush=True)
    if covered != info["covered_pixels"]:
        raise ValueError(f"Unexpected total coverage in {folder}")
    for array in (xyz, mask, gray):
        array.flush()
    (dest / "ready").write_text(str(covered))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backup", type=Path, metavar="BACKUP")
    parser.add_argument("base", type=Path, metavar="BASE")
    args = parser.parse_args()
    args.base.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=args.base) as tmp:
        for n in (90, 91):
            stitch(args.backup / "sheets" / f"turn_-0{n}", Path(tmp) / f"all{n}")
        for n in (90, 91):
            (Path(tmp) / f"all{n}").rename(args.base / f"all{n}")


if __name__ == "__main__":
    main()
