"""Surface campaigns for operation_science, using the candidate C++ SLIM adapter."""

import json
import os
import shutil
from contextlib import closing
from importlib.metadata import version
from pathlib import Path

import numpy as np
from winding_field.util import atomic_json, file_sha


def load(path):
    return json.loads(path.read_bytes())


def surface_pair(run, root):
    from test_surface_dataset import surface_case

    case = surface_case.__wrapped__(root)
    launcher = Path(os.environ["SPREZZATURA_SURFACE_APP"]).resolve(strict=True)
    base = [
        "--field",
        root / "field.npy",
        "--metadata",
        root / "field.npy.json",
        "--app-run",
        launcher,
    ]
    probe = root / "probe"
    atlas = root / "atlas"
    with run(
        "surface-probe",
        *base,
        "--config",
        case["path"],
        "--work",
        probe,
        "--output",
        root / "surface",
        diagnostic=root / "surface/receipt.json",
    ):
        result = load(probe / "result.json")
        assert result["status"] == "EXPORTED_UNCERTIFIED"
        assert result["seed"]["seed_xyz"] == [16, 26, 38]
        assert result["export_receipt"]["preview"]["window"] == [0, 3000]
        check_stack(root / "surface")
    with run(
        "surface-atlas",
        *base,
        "--inputs",
        probe / "inputs.json",
        "--output",
        atlas,
        "--max-depth",
        0,
        "--max-charts",
        1,
        "--budget-seconds",
        30,
        diagnostic=atlas / "result.json",
    ):
        result = load(atlas / "result.json")
        assert result["status"] == "EXPORTED_UNCERTIFIED"
        assert result["atlas_status"] == "PASS"
        assert result["required_charts"] == result["successful_charts"] == 1
        assert result["validation"]["status"] == "NOT_EVALUATED"
        check_stack(atlas / "atlas/chart-000")


def check_stack(folder):
    # The fixture is a ZYX ramp. The generated plane has world x=16.
    with (
        np.load(folder / "grid.npz") as grid,
        np.load(folder / "ct_stack.npz") as stack,
    ):
        np.testing.assert_array_equal(grid["pitch_um"], [24, 24])
        np.testing.assert_array_equal(stack["depth_offsets"], [0])
        mask = stack["valid"][0]
        assert mask.sum() > 0
        x, y, z = grid["points_xyz"][mask].T
        np.testing.assert_allclose(x, 16, rtol=0, atol=1e-10)
        expected = (z - 30) / 2 * 18 * 14 + (y - 20) * 14 + (x - 10)
        np.testing.assert_allclose(
            stack["values"][0][mask], expected, rtol=0, atol=1e-4
        )


def patch_resume(run, root):
    from ct_fixture import write_ct
    from test_native_geometry import plane_bundle
    from winding_field.flattening import module_file, patches
    from winding_field.flattening.patch_mapping import write_key_mapping

    mesh = plane_bundle(root, nx=9, ny=7)
    z, y, x = np.indices((12, 13, 15))
    ct = write_ct(root / "ct.zarr", (x + 2 * y + 3 * z).astype("u1"))
    frame = {"id": "test", "voxel_um": 1.0, "origin_xyz_um": [0, 0, 0]}
    cfg = patches.settings(
        {
            "output_frame": frame,
            "pitch_um": 1.0,
            "tile_size": 4,
            "disk_reserve_gib": 0.001,
            "cache_dir": str(root / "cache"),
        }
    )
    source = root / "original/patches"
    level = source / "level-0000"
    level.mkdir(parents=True)
    # Seed a real, partially rasterized checkpoint on an analytical planar chart.
    with (
        patches.open_mesh(mesh) as (reader, semantics),
        closing(patches.PatchCT(str(ct), source.parent, cfg)) as volume,
    ):
        v, f, vi, fi, vk, fk = patches.read_level(
            reader, 0, memory_gib=cfg["memory_gib"]
        )
        mapped = {
            "world": v,
            "faces": f,
            "uv": v[:, :2].copy(),
            "display": np.ones(len(f), bool),
            "source_face_rows": np.arange(len(f), dtype=np.int64),
        }
        np.savez(level / "map.npz", **mapped, source_vertex_ids=vi, source_face_ids=fi)
        mapping = write_key_mapping(level, reader, vk, fk)
        identity = {
            "source": semantics,
            "mesh_sha256": reader.manifest_sha,
            "settings": cfg,
            "ct": volume.identity,
            "native": {"recipe": "analytical-plane"},
            "export_tifxyz": False,
            "implementation_sha256": file_sha(patches.__file__),
            "kernel_sha256": {
                name: file_sha(module_file(name))
                for name in ("patch_pipeline", "patch_mapping", "native_ct_sampling")
            },
            "runtime": {name: version(name) for name in ("numpy", "scipy", "Pillow")},
        }
        atomic_json(source / "IDENTITY.json", identity)
        atomic_json(level / "MAP-REPORT.json", {"method": "analytical-plane"})
        tiles = patches.render_map(
            mapped,
            level / "render",
            lambda xyz: volume.sample(xyz, frame),
            frame,
            pitch_um=cfg["pitch_um"],
            tile_size=cfg["tile_size"],
            binding={
                "identity": identity,
                "map_sha256": mapping["map_sha256"],
                "slot": 0,
            },
        )["tiles"]
        assert len(tiles) > 1
        volume.validate_used()
    shutil.rmtree(level / "render" / tiles[-1]["directory"])
    atomic_json(root / "config.json", {})
    output = root / "continued"
    with run(
        "winding_field.flattening.patch_continue",
        "--source-export",
        source,
        "--mesh-bundle",
        mesh,
        "--source-identity-sha256",
        file_sha(source / "IDENTITY.json"),
        "--config",
        root / "config.json",
        "--output",
        output,
        diagnostic=output / "FAILED.json",
    ):
        result = load(output / "PATCHES.json")
        assert (
            result["status"] == "PATCHES_READY_DIAGNOSTIC"
            and not result["physical_acceptance"]
        )
        assert result["ct_ledger_sha256"] == file_sha(output / "ct-chunks.sqlite")
        assert result["raster_continuation"]["reused"] == len(tiles) - 1
        assert result["raster_continuation"]["rendered"] == 1
        for before, after in zip(
            tiles, result["levels"][0]["rendering"]["tiles"], strict=True
        ):
            assert before["directory"] == after["directory"]
            for name in ("image.png", "mask.png"):
                path = output / "patches/level-0000/render" / after["directory"] / name
                assert before["files"][name] == after["files"][name] == file_sha(path)


# Git blobs from the original validation stage, extracted as documented in
# docs/migration/operation-replay.md. Never trust a caller's replacement pair.
HELENA_COMMIT = "94b07965d2687446f47ce9b7274b7477193bb74c"
HELENA_PINS = (
    "f209a23de37504c879feb70b2bfb1cae17ef070e202d8435f23a88799ae55ac6",
    "503ffc0db06d720001bce38e776f4756e9e092472327ea1c51a4598de37814e6",
)


def geometry_gate(run, root):
    """Invoke only the original external gate with independently supplied digests."""
    from winding_field.surface_geometry_check import TOOLS

    if not all(os.environ.get(name) for name in HELENA_SETTINGS):
        raise ValueError("incomplete Helena inputs")
    tools = Path(os.environ["SPREZZATURA_HELENA_TOOLS"]).resolve(strict=True)
    pins = tuple(os.environ[name] for name in HELENA_SETTINGS[1:])
    if pins != HELENA_PINS:
        raise ValueError("Helena tool hash mismatch")
    for script, expected in zip(TOOLS, pins, strict=True):
        if file_sha(tools / script) != expected:
            raise ValueError("Helena tool hash mismatch")
    inputs = root.parent / "surface_pair"
    atlas = inputs / "atlas/atlas"
    grid = atlas / "chart-000/grid.npz"
    output = root / "geometry"
    evidence = {
        "helena_revision": HELENA_COMMIT,
        "gate_sha256": pins[0],
        "policy_sha256": pins[1],
    }
    with run(
        "surface-geometry-check",
        "--grid",
        grid,
        "--source-receipt",
        atlas / "receipt.json",
        "--metadata",
        inputs / "field.npy.json",
        "--registration-report",
        inputs / "atlas/result.json",
        "--origin-dir",
        tools,
        "--tools",
        tools,
        "--gate-sha256",
        pins[0],
        "--policy-sha256",
        pins[1],
        "--output",
        output,
        diagnostic=output / "result.json",
        evidence=evidence,
    ):
        import tifffile

        result = load(output / "result.json")
        assert result["status"] == "PASS" and result["returncode"] == 0
        assert tuple(result["tools"][name]["sha256"] for name in TOOLS) == pins
        assert result["conversion"]["source_grid_sha256"] == file_sha(grid)
        assert result["gate_receipt_sha256"] == file_sha(output / "gate.json")
        assert result["physical_sheet_acceptance"] == "UNMEASURED"
        measured = result["gate_surface"]
        assert load(output / "gate.json")["surfaces"] == [measured]
        assert measured["measurement_complete"] is True
        assert measured["geometry_qc_state"] == "GEOMETRY_CERTIFIED"
        assert measured["status"] == "PASS" and measured["hard_defects_observed"] == 0
        # On this analytical plane every sampled cell should have the same orientation.
        report = measured["fold_back"]
        mask = output / "tifxyz/FOLD_BACK_MASK.tif"
        assert report["mask"]["path"] == mask.name
        assert report["mask"]["sha256"] == file_sha(mask)
        folded = tifffile.imread(mask)
        with np.load(grid) as bundle:
            rows, cols = bundle["valid"].shape
        assert folded.shape == (rows - 1, cols - 1)
        assert folded.dtype == np.uint8 and not folded.any()
        assert report["cells"] == report["pairs"] == 0
        evidence.update(
            source_grid_sha256=result["conversion"]["source_grid_sha256"],
            gate_receipt_sha256=result["gate_receipt_sha256"],
            fold_mask_sha256=report["mask"]["sha256"],
            valid_triangles=measured["grid"]["valid_triangle_count"],
        )


HELENA_SETTINGS = (
    "SPREZZATURA_HELENA_TOOLS",
    "SPREZZATURA_HELENA_GATE_SHA256",
    "SPREZZATURA_HELENA_POLICY_SHA256",
)
GROUPS = (surface_pair, patch_resume)
BLOCKERS = {}
if any(key in os.environ for key in HELENA_SETTINGS):
    GROUPS += (geometry_gate,)
else:
    BLOCKERS["surface-geometry-check"] = (
        "Requires the original Helena geometry gate and integrity policy with verified SHA-256 pins."
    )
