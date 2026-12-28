"""Run with python benchmarks/turn_slim/test_fan_bound.py."""

import math
import unittest

import numpy as np
from fan_bound import audit, certify


class TestFans(unittest.TestCase):
    def setUp(self):
        self.v = np.array(
            [[0, 0, 0], [1, 0, 1], [0, 1, 1], [-1, 0, 1], [0, -1, 1]], dtype=float
        )
        self.f = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]])

    def test_cone_and_saddle(self):
        # Four 60 degree (or 120 degree) corners must flatten to a sum of 360.
        # Project onto XY with scale 1+e. Each face has stretches 1+e and
        # (1+e)/sqrt(3). This reaches the bound exactly.
        for sense in ("deficit", "excess"):
            result = audit(self.v, self.f, certify_count=True)
            self.assertEqual(result["proved_over_1pct_at_least"], 1)
            self.assertEqual(result["required_cut_edges_at_least"], 1)
            self.assertEqual(result["closed_fans"], 1)
            self.assertEqual(result["screen_over_1pct"], 1)
            self.assertEqual(result["witness"]["sense"], sense)
            self.assertAlmostEqual(result["lower_bound"], 2 - math.sqrt(3), places=9)
            self.assertFalse(certify(self.v, 270, 1000, sense))
            self.v[[1, 3], 2] = -1

    def test_plane(self):
        self.v[:, 2] = 0
        self.assertEqual(audit(self.v, self.f)["lower_bound"], 0)
        for sense in ("deficit", "excess"):
            self.assertFalse(certify(self.v, 0, 1, sense))

    def test_sensitivity_filter(self):
        self.v[:, 2] = 0
        self.assertEqual(audit(self.v, self.f, interior=True)["closed_fans"], 1)
        self.v[1, 0] = 0.001
        self.assertEqual(audit(self.v, self.f, interior=True)["closed_fans"], 0)
        self.v[1, 0] = 1
        self.v[1, 2] = 0.01
        self.assertEqual(audit(self.v, self.f, interior=True)["closed_fans"], 0)

    def test_ineligible_fans(self):
        for faces in (
            self.f[:-1],
            self.f[[0, 1, 2, 2]],
            np.vstack((self.f, self.f)),
            np.array([[0, 1, 2], [0, 2, 1], [0, 3, 4], [0, 4, 3]]),
        ):
            self.assertEqual(audit(self.v, faces)["closed_fans"], 0)
        self.v[1] = self.v[0]
        self.assertEqual(audit(self.v, self.f)["closed_fans"], 0)


if __name__ == "__main__":
    unittest.main()
