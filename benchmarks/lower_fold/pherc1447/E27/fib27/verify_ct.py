"""Rebuild the frozen detector patch from the original level-zero CT at depth -2."""

import os
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from prepare import DIR, check, read, sha, write


def verify(root: Path) -> None:
    data = read(DIR / "input.json")
    fib = root / "fibres"
    roi = fib / "seam-91--2"
    pred = roi / "eight/fibers.json"
    check(sha(pred) == data["detection"], "detection")
    check(
        sha(fib / "model.safetensors") == data["detector"]["weights_sha256"], "weights"
    )
    check(sha(DIR / "inputs/ct.npy") == data["ct"], "CT")
    y, x = data["crop"]["offset_yx"]
    region = (slice(y, y + 512), slice(x, x + 512))
    cfg = read(DIR / "plain/config.json")
    origin = np.array(cfg["ct_grid"]["origin_xyz"])
    xyz = np.load(DIR / "plain/sheet/xyz.npy", mmap_mode="r")[region] / 8.64
    normals = np.load(DIR / "plain/sheet/normals.npy", mmap_mode="r")[region]
    base = np.load(fib / "AB91/input.npz")
    patch = np.load(roi / "input.npz")
    mask = base["mask"]
    check(
        np.array_equal(mask, patch["mask"])
        and np.array_equal(base["xyz_vox"], xyz, equal_nan=True),
        "crop",
    )
    check(
        np.array_equal(patch["xyz_vox"][mask], (xyz - 2 * normals)[mask]),
        "detector support",
    )
    vol = np.load(DIR / "inputs/ct.npy", mmap_mode="r")
    q = (
        ((xyz[mask] * 8.64 - origin) / 8.64 - 2 * normals[mask])
        .astype("f4")
        .astype("f8")
    )
    values = map_coordinates(vol, q[:, ::-1].T, order=1, output="d", cval=np.nan)
    check(np.isfinite(values).all(), "CT sampling")
    gray = np.zeros_like(patch["image"])
    gray[mask] = np.clip(np.rint(values), 0, 255)
    check(np.array_equal(gray, patch["image"]), "detector image")
    write(
        DIR / "detector.json",
        {
            "input_sha256": sha(roi / "input.npz"),
            "depth_vox": -2,
            "valid_pixels": int(mask.sum()),
            "matched_image": True,
            "weights_verified": True,
            "inference_repeated": False,
        },
    )


if __name__ == "__main__":
    verify(Path(os.environ["R"]))
