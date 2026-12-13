"""Deterministic arrays and tiled TIFF writers for spiral products."""

import os
from pathlib import Path

import numpy as np

import io
import zipfile


def _write_deterministic_npz(path, arrays, *, compressed=True, compresslevel=1):
    """Atomic NPZ writer with fixed ZIP timestamps so bytes depend only on arrays."""
    path = Path(path)
    part = path.with_name(f".{path.name}.part")
    mode = zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED
    kw = {"compresslevel": compresslevel} if compressed else {}
    with zipfile.ZipFile(part, "w", compression=mode, **kw) as archive:
        for name, array in arrays.items():
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.ascontiguousarray(array), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = mode
            archive.writestr(info, buf.getvalue(), **kw)
    os.replace(part, path)


def _write_tiled_tiff(path, array, *, fill=0):
    """Write a deterministic 256x256 tiled deflate TIFF with explicit tail padding."""
    import tifffile

    path = Path(path)
    array = np.asarray(array)
    h, w = array.shape

    def tiles():
        for y in range(0, h, 256):
            for x in range(0, w, 256):
                th, tw = min(256, h - y), min(256, w - x)
                tile = np.full((256, 256), fill, dtype=array.dtype)
                tile[:th, :tw] = array[y : y + th, x : x + tw]
                yield tile

    part = path.with_name(f".{path.name}.part")
    with tifffile.TiffWriter(part, byteorder="<") as writer:
        writer.write(
            tiles(),
            shape=(h, w),
            dtype=array.dtype,
            tile=(256, 256),
            compression="deflate",
            compressionargs={"level": 1},
            photometric="minisblack",
            metadata=None,
            software=False,
            maxworkers=min(4, os.cpu_count() or 1),
        )
    os.replace(part, path)
