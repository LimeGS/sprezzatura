"""Lossless per-turn storage. Pack only the numerical files of this new stage."""

import hashlib
import zipfile
from pathlib import Path

RASTERS = ("ct0.npy", "owned.npy", "sheet/mask.npy", "sheet/xyz.npy", "atlas.npz")


def sha(stream):
    return hashlib.file_digest(stream, "sha256").digest()


def pack(folder):
    root = Path(folder)
    dest = root / "rasters.zip"
    items = [k for k in RASTERS if (root / k).is_file()]
    if not items:
        return
    with zipfile.ZipFile(dest, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for k in items:
            z.write(root / k, k)
    with zipfile.ZipFile(dest) as z:
        for k in items:
            with z.open(k) as src, (root / k).open("rb") as orig:
                if sha(src) != sha(orig):
                    raise ValueError(f"round trip failed for {k}")
    for k in items:
        (root / k).unlink()
