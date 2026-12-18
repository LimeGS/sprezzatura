"""Synthetic planes and input-scale conventions for the offline Winding comparison."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import quant_pipeline
import quant_surface as surface


class SurfaceTests(unittest.TestCase):
    def test_old_binary_is_scaled_only(self):
        quant_pipeline.check_surface_input("", "scaled")
        for text in (
            "",
            "surface_input scaled",
            "surface_input raw\nsurface_input raw",
        ):
            with self.assertRaisesRegex(ValueError, "surface input"):
                quant_pipeline.check_surface_input(text, "raw")

    def test_spacing_uses_same_interior_support_and_physical_units(self):
        a = np.zeros((5, 8, 8, 8), dtype="f4")
        a[1] = np.arange(8) / 4
        b = a.copy()
        b[1] *= -2
        b[0, 0] = -9
        row = surface.compare(a, b, 2)
        self.assertEqual(row["common"], 7 * 8 * 8)
        self.assertEqual(row["spacing_samples"], 6**3)
        self.assertAlmostEqual(row["median_spacing_um"]["scaled"], 8)
        self.assertAlmostEqual(row["median_spacing_um"]["raw"], 4)
        self.assertAlmostEqual(row["band_dice"], 14 / 15)
        b[1] = 1
        self.assertEqual(surface.compare(a, b, 2)["spacing_samples"], 0)
        b[0] = -9
        self.assertIsNone(surface.compare(a, b, 2)["phase_mae_turns"])
        b[4, 0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            surface.compare(a, b, 2)

    def test_ablation_independently_selects_three_heads(self):
        a = np.zeros((5, 8, 8, 8), dtype="f4")
        b = a + 1
        arms = {key: m[:, 0, 0, 0].tolist() for key, m in surface.arms(a, b, True)}
        self.assertEqual(len(arms), 8)
        self.assertEqual(arms["010"], [0, 1, 0, 0, 0])
        self.assertEqual(arms["101"], [1, 0, 1, 1, 1])
        self.assertEqual([k for k, _ in surface.arms(a, b, False)], ["000", "111"])

    def test_phase_split_holds_band_and_does_not_reorient_normals(self):
        fields = ("phase", "grad_phi_xyz", "normal_xyz", "surface_prob", "feather")
        a = dict.fromkeys(fields, 0)
        b = dict.fromkeys(fields, 1)
        arms = dict(surface.phase_arms(a, b))
        self.assertEqual(len(arms), 6)
        self.assertEqual(arms["010"], dict(a, grad_phi_xyz=1))
        self.assertEqual(arms["101"], dict(a, phase=1, normal_xyz=1))
        self.assertTrue(
            all(row["surface_prob"] == row["feather"] == 0 for row in arms.values())
        )

    def test_pair_on_identical_center_and_legacy_driver(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            binary = root / "native"
            binary.write_text(
                "#!"
                + sys.executable
                + "\n"
                + """
import os, struct, sys
device,model,ck,side,mode=sys.argv[1:]
scale=os.environ["SPREZZATURA_NN_SURFACE_INPUT"]
assert model=="winding" and scale in ("scaled", "raw")
print("surface_input",scale,file=sys.stderr)
ct=sys.stdin.buffer.read()
assert len(ct)==int(side)**3
value = 0 if mode=="bf16" else 1
sys.stdout.buffer.write(struct.pack("=f",value)*len(ct)*5)
"""
            )
            binary.chmod(0o700)
            cube = root / "ct.raw"
            cube.write_bytes(bytes(32**3))
            output = root / "result"
            with (
                patch.dict(os.environ, SPREZZATURA_NN_SURFACE_INPUT="raw"),
                redirect_stdout(StringIO()),
            ):
                surface.main(
                    [
                        "--binary",
                        str(binary),
                        "--cube",
                        str(cube),
                        "--checkpoint",
                        str(cube),
                        "--side",
                        "32",
                        "--center-side",
                        "16",
                        "--spacing-um",
                        "7.91",
                        "--output",
                        str(output),
                    ]
                )
            report = json.loads((output / "comparison.json").read_text())
            self.assertEqual(report["comparison"]["common"], 16**3)
            self.assertEqual(report["comparison"]["band_dice"], 1.0)
            for mode in ("scaled", "raw"):
                self.assertEqual(
                    (output / f"{mode}.log").read_text().strip(),
                    f"surface_input {mode}",
                )
            cmd = [quant_pipeline.OFFLINE, "bench", binary, "winding", cube, "32", cube]
            for option, expected in (
                ([], "scaled"),
                (["--surface-input", "raw"], "raw"),
            ):
                with patch.dict(os.environ, SPREZZATURA_NN_SURFACE_INPUT="raw"):
                    out = json.loads(subprocess.check_output(cmd + option))
                self.assertEqual(out["surface_input"], expected)
                for mode in ("weights", "both"):
                    self.assertEqual(out["windows"][0][mode]["phase_mae_turns"], 1)

    def test_diagnostic_requires_direct_level(self):
        plan = {"surface": {"level": 0}}
        surface.check_level(plan)
        for recipe in (
            {},
            {"surface": {"level": 1, "turn": {}}},
            dict(plan, map_grid={}),
        ):
            with self.assertRaisesRegex(ValueError, "direct surface level"):
                surface.check_level(recipe)

    def test_probe_requires_matching_slim(self):
        surface.check_probe({"flattening": "slim"})
        for key, value in (
            ("seed", "mvc"),
            ("iterations", 1),
            ("rtol", 0.1),
            ("flattening", "spiral"),
        ):
            with self.assertRaisesRegex(ValueError, "UV probe"):
                surface.check_probe({"flattening": "slim", key: value})
