"""Synthetic tests of UV addressing, BVH witnesses and strict contact semantics."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from audit_crossings import compile_kernel, intersect, load, topo


class TestCrossings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.lib = compile_kernel(cls.tmp.name)

    def setUp(self):
        self.p = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        self.q = np.array([[0.2, 0.2, -1.0], [0.2, 0.2, 1.0], [2.0, 0.2, 1.0]])
        self.t = np.array([[0, 1, 2]], np.int32)

    def test_piercing_and_disjoint(self):
        pairs, xyz = intersect(self.lib, self.p, self.t, self.q, self.t)
        self.assertEqual(pairs.tolist(), [[0, 0]])
        np.testing.assert_allclose(xyz, [[0.2, 0.2, 0.0]])
        self.assertEqual(
            len(intersect(self.lib, self.p, self.t, self.q + 5, self.t)[0]), 0
        )
        self.assertEqual(len(intersect(self.lib, self.q, self.t, self.p, self.t)[0]), 1)

    def test_strict_contact_only(self):
        for q in (self.p, self.q + [0.0, 0.0, 1.0]):
            self.assertEqual(len(intersect(self.lib, self.p, self.t, q, self.t)[0]), 0)

    def test_bvh_leaf_partition(self):
        many = np.vstack([self.q + [10 * i, 0, 0] for i in range(25)])
        ids = np.arange(75, dtype="i4").reshape(-1, 3)
        pairs, _ = intersect(self.lib, self.p + [110, 0, 0], self.t, many, ids)
        self.assertEqual(pairs.tolist(), [[0, 11]])

    def test_valid_quads_and_absolute_patch(self):
        folder = Path(self.tmp.name)
        patches = folder / "patch"
        patches.mkdir()
        y, x = np.indices((2, 3))
        q = np.zeros((5, 3), dtype="f4")
        np.savez(folder / "90.npz", row=y.ravel()[:5], col=x.ravel()[:5], old_xyz=q)
        np.savez(
            patches / "accepted90.npz", row=[1], col=[1], new_xyz=[[0.0, 10.0, 0.125]]
        )
        a = load(folder, [patches], 90)
        self.assertEqual(topo(a).tolist(), [[0, 1, 3], [4, 3, 1]])
        self.assertEqual(a["p"][4].tolist(), [0.0, 10.0, 0.125])
        np.savez(
            patches / "accepted90.npz", row=[1], col=[2], new_xyz=[[0.0, 10.0, 0.125]]
        )
        with self.assertRaises(ValueError):
            load(folder, [patches], 90)


if __name__ == "__main__":
    unittest.main()
