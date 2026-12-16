"""Synthetic planes and input-scale conventions for the offline Winding comparison."""

import unittest

import numpy as np
import quant_bench
import quant_surface as surface


class SurfaceTests(unittest.TestCase):
    def test_old_binary_is_scaled_only(self):
        quant_bench.check_surface_input("", "scaled")
        for text in (
            "",
            "surface_input scaled",
            "surface_input raw\nsurface_input raw",
        ):
            with self.assertRaisesRegex(ValueError, "surface input"):
                quant_bench.check_surface_input(text, "raw")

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
