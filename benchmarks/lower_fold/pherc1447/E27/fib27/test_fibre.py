"""Small fixtures for E27. The real evidence checks run in compare.py."""

import unittest

import numpy as np

from compare import angle_data, distortion
from prepare import lift


class Fixture(unittest.TestCase):
    def setUp(self):
        self.uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        self.xyz = np.column_stack((self.uv, np.zeros(4)))
        self.faces = np.array([[0, 1, 2], [0, 2, 3]])
        self.q = np.column_stack((np.linspace(0.1, 0.9, 17), np.full(17, 0.42)))

    def test_crossing_shared_edge_is_continuous(self):
        d = lift(self.q, self.xyz, self.uv, self.faces)
        self.assertEqual(17, len(d["face"]))
        self.assertTrue(np.allclose(d["pieces"][1:, 0], d["pieces"][:-1, 1]))
        self.assertEqual([1, 0], d["face"][[0, -1]].tolist())
        self.assertTrue(np.allclose(d["pieces"][0, 0], [0.1, 0.42, 0.0]))

    def test_missing_and_doubled_preimages_are_rejected(self):
        for f in [self.faces[1:], self.faces[[0, 1, 1]]]:
            with self.assertRaisesRegex(ValueError, "preimage|candidate"):
                lift(self.q, self.xyz, self.uv, f)

    def test_isometry_and_axial_alignment(self):
        d = lift(self.q, self.xyz, self.uv, self.faces)
        a = np.radians(26)
        co, si = np.cos(a), np.sin(a)
        uv = self.uv @ np.array([[co, si], [-si, co]]) + [11.0, 17.0]
        areas, err, det = distortion(self.xyz, uv, self.faces)
        self.assertTrue(np.allclose(areas, 0.5) and np.allclose(det, 1))
        self.assertLess(err.max(), 1e-12)
        for u in (uv, -uv):
            scores = angle_data(u, self.faces, d)
            self.assertAlmostEqual(26, scores["fit"]["raw_deg"]["mean"])
            self.assertAlmostEqual(0, scores["held"]["after_fit_rotation_deg"]["mean"])

    def test_uv_inversion_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "nonpositive UV"):
            distortion(self.xyz, self.uv[:, ::-1], self.faces)


if __name__ == "__main__":
    unittest.main()
