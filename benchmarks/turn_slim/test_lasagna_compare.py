"""CPU-only tests. No Villa installation or CT data needed."""

import unittest

import numpy as np
from lasagna_compare import score


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.uv = np.indices((2, 3), dtype=float)[::-1].transpose(1, 2, 0)
        self.mask = np.ones((2, 3), dtype=bool)
        # Rigidly tilt the embedded plane. UV remains a unit grid.
        self.xyz = 8.64 * self.uv @ np.array([[0.6, 0.0, 0.8], [0.0, 1.0, 0.0]])

    def measure(self, uv):
        return score(self.xyz, self.mask, uv, 8.64)

    def test_fixed_scale_and_order(self):
        identity = self.measure(self.uv)
        self.assertAlmostEqual(identity["max"], 0)
        self.assertEqual(identity["triangles"], 4)
        self.assertEqual(identity["nonpositive"], 0)
        self.assertEqual(self.measure(self.uv[..., ::-1])["nonpositive"], 4)
        stretch = self.measure(self.uv * [1.02, 0.96])
        self.assertAlmostEqual(stretch["min_stretch"], 0.96)
        self.assertAlmostEqual(stretch["max_stretch"], 1.02)
        self.assertAlmostEqual(stretch["max"], 0.04)
        self.assertEqual(stretch["over_1pct"], 4)

    def test_principal_stretches_detect_shear(self):
        shear = np.array([[1.0, 1.0], [0.0, 1.0]])
        stats = self.measure(self.uv @ shear)
        self.assertAlmostEqual(stats["p95"], (5**0.5 - 1) / 2)

    def test_inclusive_one_percent_limits(self):
        self.xyz = np.pad(self.uv, ((0, 0), (0, 0), (0, 1)))
        metrics = score(self.xyz, self.mask, self.uv * [1.01, 0.99], 1.0)
        self.assertEqual(metrics["over_1pct"], 0)

    def test_invalid_data_is_not_dropped(self):
        self.uv[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "UV"):
            self.measure(self.uv)
        self.mask[0, 0] = False
        self.assertEqual(self.measure(self.uv)["triangles"], 2)
        self.xyz[0, 1] = self.xyz[0, 2]
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            self.measure(self.uv)


if __name__ == "__main__":
    unittest.main()
