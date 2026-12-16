"""Prepare local, private S1A inputs for whole-cube trace evaluation.

The Apache-2.0 Qual V2 pin follows components/cli/provenance/qual.json.
Its model card lists PHercParis4 (Scroll1A) as a training scroll. Exact
training region overlap is unknown. S1A is also a Fiber9Q selection set.
Treat the comparison as diagnostic. Use the Dataset004 terms for all CT
and annotations, including the raw files in the scratch directory.
"""

from __future__ import annotations

import itertools
import struct
import time
from http.client import HTTPException
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.request import urlopen

import numpy as np
from fiber9.data import _validate
from fiber9.prepare import atomic, sha256

if TYPE_CHECKING:
    from ..data import Cohort

QUAL_REV = "2a8a26a70754a5d90aeca91f9ef8e7130e6e4f81"
QUAL_URL = f"https://huggingface.co/Qualzz20/afv_fiber_9um_v2/resolve/{QUAL_REV}/checkpoint_final.pth"
QUAL_SHA = "b8519a4ce4044c93ed98af0c278628fdcdfdd8808275b3c8becd7211f38b7967"
QUAL_BYTES = 566154112


def _trusted(path: Path) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == QUAL_BYTES
        and sha256(path) == QUAL_SHA
    )


def qual_checkpoint(cache: Path, override: Path | None = None) -> Path:
    """Use a pinned local override or cache the original Hugging Face object."""
    if override is not None:
        path = Path(override).resolve()
        if not _trusted(path):
            raise ValueError("Missing Qual V2 override or SHA-256 mismatch")
        return path
    path = Path(cache).resolve() / "checkpoint_final.pth"
    if _trusted(path):
        return path
    for attempt in range(3):
        try:
            with atomic(path) as tmp:
                with urlopen(QUAL_URL, timeout=120) as response, tmp.open("wb") as out:
                    for data in iter(lambda: response.read(1 << 20), b""):
                        if out.tell() + len(data) > QUAL_BYTES:
                            raise ValueError(
                                "Qual V2 payload exceeds the expected size"
                            )
                        out.write(data)
                if not _trusted(tmp):
                    raise ValueError("Qual V2 checkpoint size or SHA-256 mismatch")
            return path
        except (OSError, HTTPException) as exc:
            if attempt == 2:
                raise RuntimeError(
                    f"Could not retrieve Qual V2 from {QUAL_URL}"
                ) from exc
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def prepare_cube(cohort: Cohort, row: dict, folder: Path) -> tuple[int, int, int]:
    """Write headerless uint8 CT in ZYX order and little-endian XYZ curves.

    Each run has its own header (family, parent, point count). The parent
    is the original annotation tree. Coordinates are local 9 µm sample
    indices. Only the native scorer converts lengths to physical units.
    """
    return _prepare(cohort, row, folder, "validation", "s1a")


def prepare_calibration(
    cohort: Cohort, row: dict, folder: Path
) -> tuple[int, int, int]:
    """Restrict ridge threshold selection to the three held-out S5 calibration cubes."""
    return _prepare(cohort, row, folder, "calibration", "s5")


def _prepare(cohort, row, folder, role, scroll):
    if (
        row["split"] != role
        or row["scroll"] != scroll
        or row["voxel_size_um"] != 9
        or row not in cohort.splits[role]
    ):
        raise ValueError(
            f"Expected a verified Dataset004 {scroll.upper()} {role} cube at 9 µm"
        )
    root = cohort.manifest.parent
    for key in ("ct", "annotations"):
        if sha256(root / row[key]) != row[key + "_sha256"]:
            raise ValueError(f"Dataset004 {key} checksum mismatch")
    ct = np.load(root / row["ct"], mmap_mode="r", allow_pickle=False)
    if ct.ndim != 3 or ct.dtype != np.uint8 or list(ct.shape) != row["shape"]:
        raise ValueError("Invalid CT volume")
    with np.load(root / row["annotations"], allow_pickle=False) as annotations:
        points, ids, family, parent = (
            annotations[k] for k in ("points_zyx", "instances", "families", "parent")
        )
    _validate(points, ids, family, parent, ct.shape)
    bounds = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    runs = len(bounds) - 1
    if (
        runs != row["counts"]["instances"]
        or len(ids) != row["counts"]["points"]
        or (np.diff(bounds) < 2).any()
    ):
        raise ValueError("Incomplete annotation runs")
    xyz = np.ascontiguousarray(points[:, ::-1], dtype="<f4")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (
        (folder / "ct.u8").open("xb") as raw,
        (folder / "truth.bin").open("xb") as truth,
    ):
        ct.tofile(raw)
        truth.write(struct.pack("<I", runs))
        for lo, hi in itertools.pairwise(bounds):
            truth.write(struct.pack("<IiI", family[lo], parent[lo], hi - lo))
            truth.write(xyz[lo:hi].tobytes())
    return ct.shape
