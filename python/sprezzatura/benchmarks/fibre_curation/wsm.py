"""WSM v3 local phase and surface support. No fibre input or phase stitching."""

from __future__ import annotations

import itertools
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter, map_coordinates, zoom
from scipy.special import expit


PIN = "f4a8747c12cf499ead3cb25ece58ee812b20f88eb102768046b8b601c720e0d9"
SIDE = 160


def layout(side: int) -> Iterator[tuple[int, tuple[int, ...], int]]:
    if side not in (256, 512):
        raise ValueError("unexpected CT size")
    starts = (0,) if side == 256 else (0, 224)
    for k, origin in enumerate(itertools.product(starts, repeat=3)):
        yield k, origin, min(side, 288)


def prepare(ct: np.ndarray, origin: tuple[int, ...], width: int) -> np.ndarray:
    volume = ct[tuple(slice(t, t + width) for t in origin)]
    blurred = gaussian_filter(volume, sigma=0.65, output=np.float32)
    return (
        zoom(blurred, SIDE / width, order=1, mode="nearest", grid_mode=True)
        .round()
        .astype(np.uint8)
    )


def native(
    patch: np.ndarray, worker: Path, checkpoint: Path, device: str
) -> tuple[np.ndarray, np.ndarray]:
    """Use the pinned surface-maps protocol, with no model-specific Python loader."""
    side = len(patch)
    if patch.shape != (side,) * 3 or patch.dtype != np.uint8:
        raise ValueError("invalid CT patch")
    result = subprocess.run(
        [worker.resolve(), "surface-maps", device, checkpoint, str(side)],
        env={**os.environ, "SPREZZATURA_NN_CHECKPOINT_SHA256": PIN},
        input=patch.tobytes(),
        stdout=subprocess.PIPE,
        check=True,
    )
    raw = np.frombuffer(result.stdout, dtype="<f4")
    n = side**3
    if raw.size != 7 * n + n // 8 or not np.isfinite(raw).all():
        raise ValueError("invalid surface-maps response")
    return expit(raw[:n]).reshape(patch.shape), raw[6 * n : 7 * n].reshape(patch.shape)


def infer(ct_path: Path, ct_hash: str, out: Path, predict) -> None:
    ct = tifffile.memmap(ct_path, mode="r")
    for k, origin, width in layout(len(ct)):
        path = out / f"{ct_path.stem}-{k}.npz"
        band, phase = predict(prepare(ct, origin, width))
        np.savez(
            path,
            band=band,
            phase=phase,
            origin=origin,
            width=width,
            ct_sha256=ct_hash,
            wsm_sha256=PIN,
            source="ct_only",
        )


def tile(
    path: Path, origin: tuple[int, ...], width: int, ct_hash: str
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        if (
            str(z["source"]) != "ct_only"
            or str(z["ct_sha256"]) != ct_hash
            or str(z["wsm_sha256"]) != PIN
            or float(z["width"]) != width
            or not np.array_equal(z["origin"], origin)
        ):
            raise ValueError(f"WSM provenance or geometry mismatch: {path}")
        band, phase = z["band"], z["phase"]
        if (
            band.shape != (SIDE,) * 3
            or phase.shape != band.shape
            or not np.isfinite(phase).all()
            or not np.isfinite(band).all()
            or np.min(band) < 0
            or np.max(band) > 1
        ):
            raise ValueError(f"invalid WSM data: {path}")
        return band, phase


def sample(grid: np.ndarray, points: np.ndarray) -> np.ndarray:
    return map_coordinates(
        grid, points.T, order=1, mode="nearest", output=np.float32, prefilter=False
    )


def sample_local(
    points: np.ndarray,
    origin: tuple[int, ...],
    width: int,
    band: np.ndarray,
    phase: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    coords = (points - np.array(origin) + 0.5) * (SIDE / width) - 0.5
    invalid = np.any((coords < 0) | (coords > SIDE - 1), axis=1)
    b, p = sample(band, coords), sample(phase, coords)
    b[invalid] = 0
    p[invalid] = np.nan
    return b, p
