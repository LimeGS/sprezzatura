"""Invariants for local corrections and CT continuity."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion

from assemble import apply_to_original, svd_metric, triangles
from paths import trace
from relax_uv import fit
from separate import guard
from surface import minimum


class PatchTests(unittest.TestCase):
    def test_continuous_nearest(self):
        tri = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
        self.assertAlmostEqual(minimum(tri, [0.1, 0.1, 0.3]), 0.3)
        self.assertAlmostEqual(minimum(tri, [1.0, 1.0, 0.0]), 2**-0.5)
        self.assertAlmostEqual(minimum(tri, [-1.0, 0.0, 0.0]), 1.0)

    def test_density_break(self):
        z, y, _x = np.indices((45, 45, 45))
        vol = (20 + 190 * np.exp(-((y - 22) ** 2 + (z - 22) ** 2) / 4)).astype("u1")
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "ct.npy"
            for cut in [False, True]:
                if cut:
                    vol[:, :, 28:] = 0
                np.save(f, vol)
                _, _, ok = trace(np.load(f, "r"), np.array([[22.0, 22.0, 22.0]]))
                self.assertEqual(bool(ok.all()), not cut)
                self.assertTrue(ok[0, 6])

    def test_peer_guard(self):
        p = [np.array([[0.0, 0.0, 0.0]]), np.array([[7.0, 0.0, 0.0]])]
        q = [a.copy() for a in p]
        q[0][0, 0] = 0.3
        guard(p, q)
        self.assertGreaterEqual(np.linalg.norm(q[0] - q[1]), 7.0)
        np.testing.assert_array_equal(q[1], p[1])

    def test_nonoverlapping_uv(self):
        y, x = np.mgrid[:7, :7].astype(float)
        a = np.stack([x, y], axis=-1)
        p = np.stack([x, y, x * 0], axis=-1)
        valid = np.ones(x.shape, bool)
        valid[1:4, 2] = False
        k = binary_erosion(valid, np.ones((3, 3)))
        f = triangles(valid, valid)
        old = a.copy()
        old[k] += 0.15
        new = fit(p, old, k, f)
        np.testing.assert_array_equal(new[~k], a[~k])
        self.assertLess(svd_metric(p, new, f).max(), svd_metric(p, old, f).max())
        with self.assertRaises(ValueError):
            svd_metric(p, new[..., ::-1], f)

    def test_chain_checks(self):
        ref = {
            "row": np.array([2]),
            "col": np.array([3]),
            "old_xyz": np.zeros((1, 3)),
            "new_xyz": np.ones((1, 3)),
            "before": np.array([40]),
            "after": np.array([50]),
        }
        delta = {k: v.copy() for k, v in ref.items()}
        with self.assertRaises(ValueError):
            apply_to_original(ref, delta)
        delta["old_xyz"][:] = 1
        delta["new_xyz"][:] = 2
        out = apply_to_original(ref, delta)
        np.testing.assert_array_equal(out["old_xyz"], ref["old_xyz"])
        np.testing.assert_array_equal(out["new_xyz"], np.full((1, 3), 2))

    def test_adjacent_and_overlap(self):
        from verify_artifact import nonoverlap

        tri = np.array([[[0, 0], [1, 0], [0, 1]], [[1, 1], [0, 1], [1, 0]]], float)
        self.assertEqual(nonoverlap(tri), 1.0)
        tri[1] -= 0.05
        with self.assertRaises(ValueError):
            nonoverlap(tri)
