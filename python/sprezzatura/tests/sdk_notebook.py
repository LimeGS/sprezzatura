"""Compare the archived SDK and CLI with their nine-stage notebook in isolation."""

from __future__ import annotations

import hashlib
import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REFERENCE = "d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2"
ROOT = Path(os.environ["SPREZZATURA_REFERENCE_CHECKOUT"]).resolve(strict=True)
CLI = ROOT / "components/cli"
NOTEBOOK = CLI / "notebooks/scroll_winding_surface_to_spiral.ipynb"


def setUpModule() -> None:
    revision = subprocess.check_output(
        ["git", "-C", ROOT, "rev-parse", "HEAD"], text=True
    )
    if revision.strip() != REFERENCE or subprocess.check_output(
        ["git", "-C", ROOT, "status", "--porcelain"]
    ):
        raise RuntimeError(f"Use a clean reference checkout at {REFERENCE}")
    if hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest() != (
        "e072921435426d6bbe6b10f38deba601001cef143759366aab21849a8a4b181e"
    ):
        raise RuntimeError("Archived notebook digest mismatch")


def stage(number: int, scope: dict, **forms: object) -> None:
    source = "".join(json.loads(NOTEBOOK.read_bytes())["cells"][2 * number]["source"])
    for name, value in forms.items():
        (line,) = (
            line
            for line in source.splitlines()
            if line.startswith(name + " = ") and "# @param" in line
        )
        source = source.replace(line, f"{name} = {value!r}")
    exec(compile(source, f"{NOTEBOOK}:stage-{number}", "exec"), scope)  # noqa: S102


def fixture(root: Path, scope: dict) -> None:
    """Generate rings, axial fibres and a radial phase map, without network access."""
    from avf_spline_generator.afv import export_afv
    from winding_field.io import Volume
    from winding_field.winding_surface import tile_feather_weights

    spacing = (48.0,) * 3
    shape = (16, 64, 64)
    z, y, x = np.indices(shape)
    x, y = x - 31.5, y - 31.5
    radius = np.hypot(x, y)
    phase = radius / 5
    probability = 0.5 + 0.4 * np.cos(2 * np.pi * phase)
    write_ct = runpy.run_path(str(CLI / "tests/ct_fixture.py"))["write_ct"]
    source = write_ct(
        root / "rings.zarr", (255 * probability).astype("u1"), spacing=spacing
    )
    scan = {
        "type": "zarr",
        "origins": [
            {
                "path": source.name,
                "access_roots": [{"url": str(root), "usage": "public-read"}],
            }
        ],
    }
    volume = {"properties": {"pixel_size_um": spacing[0]}, "data": [scan]}
    catalog = {"samples": {scope["SCROLL"]: {"volumes": {scope["SCAN_ID"]: volume}}}}
    (scope["CT_CACHE"] / "catalog.json").write_text(json.dumps(catalog))
    reader = Volume(str(source))
    try:
        frame = hashlib.sha256(
            json.dumps(reader.identity, separators=(",", ":"), sort_keys=True).encode()
        ).hexdigest()
    finally:
        reader.close()
    points = [
        np.array([[i, j, h] for h in (1, 8, 14)])
        for i, j in ((1, 32), (32, 1), (32, 62), (62, 32), (16, 32), (48, 32))
    ]
    export_afv(
        [(2, (p - 0.5) / 2) for p in points],
        root / "fibres.afv",
        voxel_um=spacing[0],
        origin_xyz=[0] * 3,
        volume_shape=shape,
    )
    tile = root / "prediction.npz"
    np.savez_compressed(
        tile,
        surface_prob=probability.astype("f4"),
        phase=phase.astype("f4"),
        normal_xyz=np.stack([x / radius, y / radius, 0 * z], -1).astype("f4"),
        feather=tile_feather_weights(shape),
        embedding=np.eye(8, dtype="f4")[np.rint(phase).astype(int) % 8],
    )
    prediction = {
        "id": "rings",
        "path": str(tile),
        "sha256": hashlib.sha256(tile.read_bytes()).hexdigest(),
        "shape_zyx": shape,
        "origin_xyz": [0] * 3,
        "spacing_xyz": spacing,
    }
    manifest = {
        "schema": "winding-tiles-v1",
        "frame": frame,
        "voxel_um": spacing[0],
        "spacing_xyz": spacing,
        "tiles": [prediction],
    }
    (root / "prediction.json").write_text(json.dumps(manifest))


class InstalledNotebook(unittest.TestCase):
    cuda_export = False

    def test_shared_defaults(self):
        from sprezzatura import scroll
        from winding_field.scroll import _parser

        parser = _parser()
        cases = [
            (
                scroll.ScrollPlan(
                    source="ct",
                    voxel_um=1.0,
                    field_spacing_um=2.0,
                    fibres="afv",
                    output="plan",
                ),
                "plan --source ct --voxel-um 1 --field-spacing-um 2 --fibres afv --output plan",
            ),
            (scroll.ScrollTiles(plan="plan"), "tiles plan"),
            (
                scroll.ScrollMerge(plan="plan", output="joined"),
                "merge plan --output joined",
            ),
        ]
        for request, command in cases:
            parsed = vars(parser.parse_args(command.split()))
            parsed.pop("action")
            self.assertEqual(vars(request), parsed)
        with self.assertRaisesRegex(ValueError, "jobs"):
            scroll.ScrollTiles(plan="plan", jobs=-1).execute()
        with tempfile.TemporaryDirectory() as tmp:
            recipe = Path(tmp) / "recipe.json"
            recipe.write_text("{}")
            with self.assertRaisesRegex(ValueError, "descriptor"):
                scroll.SpiralRecipe.load(recipe)

    def test_published_pins_and_integrated_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            scope = {}
            forms = {"USE_DRIVE": False, "WORK_DIRECTORY": tmp}
            stage(1, scope, **forms, RUNTIME="published")
            self.assertEqual(scope["REPO_REF"], "v2.1.1")
            self.assertEqual(
                scope["EXPECTED_CLI"], "f15072574c9ce089ea3dc9f49fba40ea92e10754"
            )
            self.assertEqual(
                scope["EXPECTED_CORE"], "9e43c8aa52cfa3de7ffc286a347410e8f36366eb"
            )
            stage(1, scope, **forms, CHECKOUT=str(ROOT), EXPECTED_REVISION="0" * 40)
            with self.assertRaisesRegex(RuntimeError, "Unexpected checkout revision"):
                stage(2, scope)
            self.assertIsNone(scope["scroll_sdk"])

    def test_integrated(self):
        if self.cuda_export:
            import torch

            self.assertTrue(
                torch.cuda.is_available(), "CUDA notebook requires a real device"
            )
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["MPLBACKEND"] = "Agg"
        revision = subprocess.check_output(
            ["git", "-C", ROOT, "rev-parse", "HEAD"], text=True
        ).strip()
        scope = {}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage(
                1,
                scope,
                USE_DRIVE=False,
                WORK_DIRECTORY=str(root / "work"),
                CHECKOUT=str(ROOT),
                EXPECTED_REVISION=revision,
                WINDING_TILES=str(root / "prediction.json"),
                CACHED_CATALOG=True,
                CUSTOM_AFV_PATH=str(root / "fibres.afv"),
                CUSTOM_IN_CT_VOXELS=True,
                AFV_SOURCE="custom",
                FIELD_SPACING_UM=48.0,
                TILE_KERNEL="native",
                RUN_EXPORT_SHEETS=self.cuda_export,
                PILOT_SLAB_MM=0.8,
                HAND="1",
                TURN_MIN="-4",
                TURN_MAX="-3",
            )
            self.assertEqual(scope["RUNTIME"], "integrated")
            fixture(root, scope)
            for number in range(2, 10):
                stage(number, scope)
            self.assertEqual(scope["tiles_res"]["status"], "TILES_DONE")
            self.assertEqual(scope["plan_inputs"]["revision"], revision)
            identity = scope["plan_inputs"]["native_solver"]
            kernel = "native-cuda-v1" if self.cuda_export else "native-cpu-v1"
            self.assertEqual(identity["kernel"], kernel)
            library = Path(
                os.environ[
                    "WF_CUDA_LIBRARY" if self.cuda_export else "WF_SOLVER_LIBRARY"
                ]
            )
            self.assertEqual(
                identity["library_sha256"],
                hashlib.sha256(library.read_bytes()).hexdigest(),
            )
            if self.cuda_export:
                self.check_export(scope)

            self.assertTrue(scope["plotted_turn"])
            self.assertGreater(scope["spiral_meta"]["turns_written"], 0)
            # Repeat extraction through the installed command. Compare the geometry
            # and its normalized recipe independently of timestamps and paths.
            target = root / "command"
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-m",
                    "winding_field",
                    "extract-spiral",
                    "--config",
                    scope["recipe_path"],
                    "--scroll",
                    scope["SCROLL"],
                    "--scan",
                    scope["SCAN_ID"],
                    "--cache",
                    scope["CT_CACHE"],
                    "--offline",
                    "--turns",
                    str(scope["k0"]),
                    str(scope["k1"]),
                    "--slab",
                    str(scope["PILOT_EXTRACT_PLANES"]),
                    "--output",
                    target,
                ],
                check=True,
            )
            command = json.loads((target / "SPIRAL.json").read_bytes())
            for key in ("status", "turns_written", "recipe_sha256"):
                self.assertEqual(scope["spiral_meta"][key], command[key])
            for folder in scope["extracted_dirs"]:
                for filename in ("x.tif", "y.tif", "z.tif", "mask.tif"):
                    self.assertEqual(
                        (folder / filename).read_bytes(),
                        (target / "turns" / folder.name / filename).read_bytes(),
                    )
            receipt = scope["SPIRAL_OUT"] / "SPIRAL.json"
            saved = receipt.read_bytes()
            for number in (4, 5, 6, 7):
                stage(number, scope)
            self.assertEqual(receipt.read_bytes(), saved)
            (scope["extracted_dirs"][0] / "mask.tif").write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "mask.tif"):
                stage(7, scope)

    def check_export(self, scope: dict) -> None:
        """Check the actual integrated exporter, then resume the same committed turn."""
        self.assertTrue(scope["rendered_levels"])
        before = dict(scope["rendered_levels"])
        for level in before:
            turn = scope["EXPORTS_DIR"] / level
            identity = json.loads((turn / "IDENTITY.json").read_bytes())
            self.assertEqual(
                identity["settings"]["parameterizer"]["recipe"], "cuda-resident-fp64-v1"
            )
            self.assertTrue(list(turn.rglob("tifxyz/x.tif")))
        stage(9, scope)
        self.assertEqual(before, scope["rendered_levels"])


if __name__ == "__main__":
    if sys.argv[1:] == ["--cuda-export"]:
        InstalledNotebook.cuda_export = True
        sys.argv[1:] = ["InstalledNotebook.test_integrated"]
    unittest.main()
