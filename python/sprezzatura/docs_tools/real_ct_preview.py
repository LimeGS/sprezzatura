"""Run the private CT notebook and optionally illustrate a local copy of the portal."""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import sys
from itertools import product
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
BOOK = Path("notebooks/real-ct.ipynb")


def illustrate(site: Path, stage: str, png: bytes) -> None:
    if not png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"Invalid figure for {stage}")
    image = f"ct-{stage}.png"
    (site / "assets" / image).write_bytes(png)
    tag = f'<div data-ct-stage="{stage}"></div>'
    url = "../../assets/" + image
    figure = (
        f'<figure><a href="{url}"><img src="{url}" alt="PHerc0139 {stage} comparison"></a>'
        "<figcaption>Private CT · PHerc0139 · Vesuvius Challenge and ScrollPrize/villa. "
        "Select the figure for full size.</figcaption></figure>"
    )
    for page in (site / "pipeline" / stage, site / BOOK.with_suffix("")):
        index = page / "index.html"
        text = index.read_text()
        if text.count(tag) != 1:
            raise ValueError(f"Missing or duplicate {stage} slot in {index}")
        index.write_text(text.replace(tag, figure))


def check_output(out: Path, site: Path | None) -> None:
    target = out.resolve()
    if site and target.is_relative_to(site.resolve()):
        raise ValueError("Keep private output outside the original site")
    if (
        target.is_relative_to(ROOT)
        or target.exists()
        or any((parent / ".git").exists() for parent in target.parents)
    ):
        raise ValueError("Use a new private directory outside Git")


def viewer_data(work: Path) -> dict[str, Any]:
    """Read the completed notebook workspace. X varies fastest in each array."""
    import numpy as np
    from PIL import Image

    crop = work / "crop"
    cpu = crop / "cpu"
    prep = cpu / "prepare/complete"
    solve = cpu / "solve/sweep-1"
    partial = work / "partial/sweep-1"
    plan = work / "model/winding/winding-surface"
    bundle = cpu / "products/render/data/tifxyz"

    def read(path: Path) -> dict[str, Any]:
        return json.loads(path.read_bytes())

    grid = read(crop / "cpu-source.json")["grid"]
    shape = tuple(grid["shape_zyx"])
    meta = read(bundle / "meta.json")
    raster = tuple(meta["shape_yx"])

    def volume(path: Path, components: tuple[int, ...] = ()) -> np.ndarray:
        array = np.load(path, allow_pickle=False)
        if array.shape != shape + components:
            raise ValueError(f"Invalid volume shape in {path.name}")
        return array

    def image(name: str) -> np.ndarray:
        with Image.open(bundle / (name + ".tif")) as handle:
            array = np.array(handle)
        if array.shape != raster:
            raise ValueError(f"Invalid raster shape in {name}")
        return array

    def flat(array: np.ndarray) -> list[Any]:
        if array.dtype == np.bool_:
            array = array.astype(np.uint8)
        return array.ravel().tolist()

    def masked(array: np.ndarray, valid: np.ndarray) -> list[Any]:
        # Assign null only at missing pixels. Never turn a valid zero into a gap.
        result = array.astype(object)
        result[~valid] = None
        return flat(result)

    (tile,) = read(plan / "winding_tiles.json")["tiles"]
    archive = (plan / tile["path"]).resolve(strict=True)
    if not archive.is_relative_to(plan.resolve()):
        raise ValueError("Unexpected WSM tile location")
    with np.load(archive, allow_pickle=False) as maps:
        prob = maps["surface_prob"]
    if prob.shape != shape or not np.all((prob >= 0) & (prob <= 1)):
        raise ValueError("Invalid WSM probability volume")

    covered = image("mask") > 0
    layers, valid = [], []
    for i in range(3):
        layer = image(f"layers/{i:04}")
        mask = image(f"layers/{i:04}-mask") > 0
        if (mask & ~covered).any() or not np.array_equal(np.isfinite(layer), mask):
            raise ValueError(f"Invalid CT mask for layer {i}")
        layers.append(masked(layer, mask))
        valid.append(flat(mask))

    # Convert the exported TIFXYZ samples to fractional local CT indices.
    xyz = np.stack([image(c) for c in "xyz"], axis=-1).astype(float)
    xyz = xyz * meta["voxel_um"] + meta["output_origin_xyz_um"]
    xyz = (xyz - grid["origin_xyz"]) / grid["spacing_xyz"]
    field = volume(solve / "field.npy")
    zyx = xyz[covered][:, ::-1]
    if not len(zyx) or not np.all((zyx >= 0) & (zyx <= np.array(shape) - 1)):
        raise ValueError("Expected covered points inside the CT volume")

    # Match the notebook's trilinear field sample at each covered vertex.
    start = np.minimum(np.floor(zyx).astype(int), np.array(shape) - 2)
    frac = zyx - start
    values = np.zeros(raster)
    for bit in product([0, 1], repeat=3):
        weight = np.where(bit, frac, 1 - frac).prod(axis=1)
        values[covered] += weight * field[tuple((start + bit).T)]

    points = np.argwhere(covered)
    distances = ((points - (np.array(raster) - 1) / 2) ** 2).sum(axis=1)
    audit = read(crop / "cpu-audit-result.json")
    return {
        "schema": 1,
        "shape": list(shape),
        "pitch": grid["spacing_xyz"][0],
        "sourceDepth": 6,
        "ct": flat(volume(crop / "ct.npy")),
        "prob": flat(prob),
        "observed": flat(volume(prep / "observed.npy").astype(bool)),
        "weights": flat(volume(prep / "weights.npy")),
        "target": flat(np.linalg.norm(volume(prep / "target.npy", (3,)), axis=-1)),
        "field": flat(field),
        "partial": flat(volume(partial / "field.npy")),
        "residual": read(solve / "receipt.json")["relative"],
        "partialResidual": read(partial / "receipt.json")["relative"],
        "raster": list(raster),
        "covered": flat(covered),
        "layers": layers,
        "valid": valid,
        "values": masked(values, covered),
        "xyz": masked(xyz, covered),
        "limit": read(crop / "cpu-audit.json")["max_error_sheets"],
        "maxError": audit["max_error_sheets"],
        "maxStretch": audit["max_stretch"],
        "unobservedCenters": audit["unobserved_centers"],
        "review": points[distances.argmin()].tolist(),
    }


def export_ct(work: Path, site: Path) -> None:
    """Write measured arrays and the native OBJ only in a fresh private folder."""
    destination = site / "assets/ct"
    check_output(destination, None)
    if not destination.resolve().is_relative_to(site.resolve()):
        raise ValueError("Keep CT assets inside the private copy")
    text = json.dumps(viewer_data(work), allow_nan=False, separators=(",", ":"))
    destination.mkdir(mode=0o700)
    shutil.copyfile(
        work / "crop/cpu/products/flatten/data/uv.obj", destination / "uv.obj"
    )
    (destination / "data.json").write_text(text)


def run(out: Path, build: Path, site: Path | None) -> None:
    from nbclient import NotebookClient
    from nbformat import read, validate, write

    check_output(out, site)
    source = ROOT / "docs" / BOOK
    if site and (site / BOOK).read_bytes() != source.read_bytes():
        raise ValueError("Rebuild the portal with make docs-site")
    if not os.environ.get("WF_WSM_MODEL"):
        raise ValueError("Set WF_WSM_MODEL to the pinned WSM v3 checkpoint")
    if not os.access(build / "sprezzatura", os.X_OK):
        raise ValueError("Set BUILD to the Linux workflow build directory")
    notebook = read(source, as_version=4)
    validate(notebook)
    os.umask(0o077)
    out.mkdir(mode=0o700)
    env = dict(
        os.environ, SPZ_ROOT=str(ROOT), SPZ_CT_DIR=str(out), BUILD=str(build.resolve())
    )
    env.pop("PYTHONOPTIMIZE", None)
    for name in ("WF_WSM_MODEL", "WF_CT_FIXTURE"):
        if env.get(name):
            env[name] = str(Path(env[name]).resolve(strict=True))
    client = NotebookClient(notebook, timeout=1800, kernel_name="python3")
    client.execute(cwd=str(out), env=env)
    write(notebook, out / BOOK.name)
    print("Private notebook", out / BOOK.name)
    if site:
        private = out / "site"
        shutil.copytree(site, private)
        for cell in notebook.cells:
            if cell.cell_type != "code" or cell.id == "setup-run":
                continue
            stage = cell.id.removesuffix("-run")
            images = [
                o.data["image/png"]
                for o in cell.outputs
                if "image/png" in o.get("data", {})
            ]
            if len(images) != 1:
                raise ValueError(f"Expected one PNG for {stage}")
            illustrate(private, stage, base64.b64decode(images[0]))
        (work,) = out.glob("pherc0139-*")
        export_ct(work, private)
        print("Private site", private)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--site", type=Path)
    args = parser.parse_args()
    if sys.flags.optimize:
        parser.error("Enable assertions for this check")
    run(args.out.resolve(), args.build, args.site)
