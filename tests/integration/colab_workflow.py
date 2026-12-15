"""Exercise the science cells against a selected native binary, without Drive or installs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "notebooks"


def run_cell(source, context):
    # These are the two versioned repo notebooks, never data or remote code.
    exec(compile(source, "<colab-workflow>", "exec"), context)  # noqa: S102


def notebook(path, root, binary):
    cells = [
        "".join(c["source"]) for c in json.loads((ROOT / path).read_text())["cells"]
    ]
    context = {
        "RUN_ROOT": root,
        "SPREZZATURA_BIN": str(binary),
        "HAS_NVCC": False,
        "PROVIDER_BIN": "/nonexistent",
    }
    run_cell(cells[2], context)
    # Stop before the environment bootstrap. Never mount, download, or install here.
    helpers, sep, _ = cells[4].partition("HAS_NVCC, CUDA_TAG = probe_hardware()")
    if not sep:
        raise RuntimeError("Unexpected notebook bootstrap")
    run_cell(helpers, context)
    context.update(SYNTHETIC_SMOKE=True, SOLVER_DEVICE="cpu")
    return cells, context


def exercise(binary, root):
    cells, ctx = notebook(
        "02_field/03_scroll_tiles_merge_and_global_sweeps.ipynb", root, binary
    )
    run_cell(cells[6], ctx)
    assert ctx["v_res"]["windows"] == 2
    assert ctx["v_res"]["sweeps"] < ctx["GLOBAL_SWEEPS"]
    assert ctx["field_npy"].is_file()
    ctx.update(
        SYNTHETIC_SMOKE=False, SOLVE_RECIPE=str(ctx["solve_cfg"]), GLOBAL_SWEEPS=0
    )
    try:
        run_cell(cells[6], ctx)
    except RuntimeError as exc:
        if "Paused in" not in str(exc):
            raise
    else:
        raise AssertionError("Paused solve treated as complete")
    assert ctx["field_npy"] is None
    previous = ctx["solve_out"]
    ctx["GLOBAL_SWEEPS"] = 8
    run_cell(cells[6], ctx)
    assert ctx["solve_out"] == previous
    cells, ctx = notebook("00_end_to_end/01_full_scroll_pipeline.ipynb", root, binary)
    for i in (6, 8, 10):
        run_cell(cells[i], ctx)
    assert ctx["audit_res"]["support_checked"]
    ct = ctx["ct_file"]
    ctx.update(
        SYNTHETIC_SMOKE=False,
        USE_FIBRES=False,
        OBSERVATIONS="ct",
        CT_SUBPATH=str(ct),
        LEVEL_SPACING_UM=1.0,
        FIELD_SPACING_UM=1.0,
        SLAB_CELLS=2,
        GLOBAL_SWEEPS=8,
        OFFSETS_UM="-1,0,1",
    )
    for i in (6, 8, 10):
        run_cell(cells[i], ctx)
    assert ctx["audit_res"]["support_checked"]
    ctx["FIELD_SPACING_UM"] = 2
    try:
        run_cell(cells[6], ctx)
    except ValueError as exc:
        if "equal field and CT spacing" not in str(exc):
            raise
    else:
        raise AssertionError("Unplanned resolution change")
    # A signed, half-resolution linear phase. The renderer still samples the full CT.
    shape = (4, 6, 32)
    scalar = np.ones(shape, dtype="<f4")
    vector = np.zeros((*shape, 3), dtype="<f4")
    vector[..., 0] = 1
    tile = root / "test.npz"
    np.savez_compressed(
        tile,
        surface_prob=scalar,
        phase=scalar * np.arange(32) * 0.5,
        normal_xyz=vector,
        grad_phi_xyz=vector * 0.25,
        feather=scalar,
    )
    manifest = root / "winding_tiles.json"

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    manifest.write_text(
        json.dumps(
            {
                "schema": "winding-tiles-v1",
                "frame": f"{ctx['SCROLL_ID']}/{ctx['SCAN_ID']}",
                "spacing_xyz": [2, 2, 2],
                "voxel_um": 2,
                "tile_signs": [1],
                "tiles": [
                    {
                        "id": "linear",
                        "origin_xyz": [0, 0, 0],
                        "shape_zyx": shape,
                        "path": tile.name,
                        "sha256": digest(tile),
                    }
                ],
            }
        )
    )
    ctx.update(
        OBSERVATIONS="winding-import",
        MANIFEST_SUBPATH=manifest.name,
        MANIFEST_SHA256=digest(manifest),
        IMPORT_CT_SHA256=digest(ct),
    )
    for i in (6, 8, 10):
        run_cell(cells[i], ctx)
    assert ctx["audit_res"]["support_checked"]
    assert np.load(ctx["field_npy"], mmap_mode="r").shape == shape
    assert ctx["source_recipe"]["winding_manifest"]["sha256"] == digest(manifest)
    assert "ct" not in ctx["source_recipe"]
    ctx["IMPORT_CT_SHA256"] = "0" * 64
    try:
        run_cell(cells[8], ctx)
    except ValueError as exc:
        if "trusted digest" not in str(exc):
            raise
    else:
        raise AssertionError("Mismatched imported CT identity")
    assert ctx["field_npy"] is None


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Validation requires Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    os.environ["MPLBACKEND"] = "Agg"
    with TemporaryDirectory() as tmp:
        exercise(args.binary.resolve(strict=True), Path(tmp))
