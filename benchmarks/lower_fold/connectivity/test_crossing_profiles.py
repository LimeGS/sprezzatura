"""Check barycentric transport, trilinear dependency exclusion and W root logic."""

import unittest

import numpy as np

from crossing_check import positions, stencil_keys
from crossing_profiles import probes


class TestProbes(unittest.TestCase):
    def test_transport(self):
        tri = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]])
        pairs = {
            "uv90": np.array([[[5, 1], [6, 1], [5, 2]]]),
            "xyz90": tri,
            "xyz91": tri,
            "xyz": np.array([[0.25, 0.5, 0.0]]),
        }
        patch = {
            "row": [1],
            "col": [6],
            "old_xyz": np.array([[0.0, 1.0, 0.0]]),
            "new_xyz": np.array([[0.0, 1.0, 4.0]]),
        }
        _, _, q, alpha = positions(pairs, patch)
        np.testing.assert_allclose(alpha, [[0.25, 0.5, 0.25]])
        np.testing.assert_allclose(q, [[0.25, 0.5, 2.0]])

    def test_holdout(self):
        v = stencil_keys(
            np.array([[10.1, 10.2, 11.3], [11.9, 10.1, 11.5], [12.2, 10.1, 11.4]])
        )
        self.assertEqual(len(np.intersect1d(v[0], v[1])), 4)
        self.assertEqual(len(np.intersect1d(v[0], v[2])), 0)

    def test_two_ridges(self):
        class Data:
            def sample(self, key, p):
                d = p[..., 0]
                if key == "field":
                    return (d / 8.0 - 91) * 1.016
                return np.where((d < 2) | (d > 6), 140.0, 30.0)

            def phase(self, p):
                return np.zeros(p.shape[:-1])

        t = {
            "xyz": np.zeros((1, 3)),
            "level": np.array([-91.0]),
            "ct": np.array([140.0]),
        }
        for n in ("90", "91"):
            t["ct" + n] = np.full((1, 3), 130.0)
            t["uv" + n] = np.zeros((1, 3, 2), int)
        report = probes(t, Data())
        self.assertEqual(report["distinct_ct_peaks"], 1)
        self.assertAlmostEqual(report["examples"][0]["nominal_shift_vox"], 8.0)

    def test_no_pairs(self):
        self.assertEqual(probes({"xyz": []}, None)["n"], 0)


if __name__ == "__main__":
    unittest.main()
