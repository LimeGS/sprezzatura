"""Check E20 equivalence against exhaustive whole-mesh ray casts."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

import rays


class Coverage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        default = Path(__file__).resolve().parents[1] / "turn_slim/recto_rays.cpp"
        src = Path(os.environ.get("RECTO_RAYS_CPP", default))
        cls.out = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.out.cleanup)
        cls.lib = rays.library(src, Path(cls.out.name))

    def check(self, q, p, t):
        n = np.zeros_like(q)
        n[:, 2] = 1.0
        o = np.concatenate((q, q[t].mean(1)))
        axis = np.zeros_like(o)
        axis[:, 2] = 1.0

        def status(v):
            depth = rays.hits(self.lib, o, axis, v, t)
            return rays.states(depth, depth)

        baseline = status(q)
        before_veto = status(p)
        expected = (baseline == 1) & (before_veto != 1)
        veto, r = rays.audit(self.lib, q, p, n, t)
        observed = r["rounds"][0]
        self.assertEqual(int(expected[: len(q)].sum()), observed["vertex"]["lost"])
        self.assertEqual(int(expected[len(q) :].sum()), observed["centroid"]["lost"])
        np.testing.assert_array_equal(status(p)[baseline == 1], 1)
        return veto, r

    def test_shift_of_whole_triangle(self):
        q = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        veto, r = self.check(q, q + [0.0, 0.0, 0.8], np.array([[0, 1, 2]]))
        self.assertFalse(veto.any())
        self.assertEqual(r["endpoint_combinations"], 8)

    def test_lost_vertex(self):
        q = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        p = q.copy()
        p[0] = [0.1, 0.1, 0.0]
        veto, r = self.check(q, p, np.array([[0, 1, 2]]))
        self.assertEqual(veto.tolist(), [True, False, False])
        self.assertEqual(r["rounds"][0]["vertex"]["lost"], 1)

    def test_nonlocal_duplicate_centroid(self):
        # The high sheet moves into the reach of the low centroid only.
        q = np.array(
            [
                [0.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [0.0, 3.0, 0.0],
                [0.7, 0.7, 13.0],
                [1.6, 0.7, 13.0],
                [0.7, 1.6, 13.0],
            ]
        )
        p = q.copy()
        p[3:, 2] = 11.0
        veto, r = self.check(q, p, np.array([[0, 1, 2], [3, 4, 5]]))
        self.assertEqual(r["rounds"][0]["centroid"]["new_ambiguous"], 1)
        self.assertEqual(veto.tolist(), [False, False, False, True, True, True])

    def test_shared_edge_and_unchanged_geometry(self):
        q = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]
        )
        veto, r = self.check(q, q.copy(), np.array([[0, 1, 2], [3, 2, 1]]))
        self.assertFalse(veto.any())
        self.assertEqual(r["changed_faces"], 0)

    def test_normals_at_crop_boundary(self):
        q = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        n = np.full_like(q, np.nan)
        axis, missing, isolated = rays.directions(n, q, np.array([[0, 1, 2]]))
        self.assertEqual((missing, isolated), (3, 0))
        np.testing.assert_allclose(axis[:, 2], 1.0)


if __name__ == "__main__":
    unittest.main()
