"""Checks for the joint optimizer, evidence selection and local UV objective."""

import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from free_uv import differential
from recto_gate import comparison
from recto_joint import bands, faces, fit, guarded, protect, reorder
from recto_peak import energy
from recto_turn import constrain


class JointTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = tempfile.TemporaryDirectory()
        cls.addClassCleanup(d.cleanup)
        cls.lib = Path(d.name) / "joint.so"
        subprocess.run(
            [
                "g++",
                "-O2",
                "-std=c++20",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("recto_joint.cpp")),
                "-o",
                str(cls.lib),
            ],
            check=True,
        )

    def test_ambiguity(self):
        x = np.zeros((6, 31))
        x[:, 12:20] = 140
        x[1, 15] = 10
        x[2, 10] = 180
        x[3, 12] = 0
        x[4, 17] = np.nan
        x[5, 19:] = 140
        p = bands(x, strict=True)
        self.assertEqual(np.flatnonzero(p[:, 1]).tolist(), [0])
        self.assertLess(p[0, 0], -3.0)
        phase = np.zeros((6, 9))
        self.assertEqual(guarded(p, phase)[0], -2.0)
        phase[0, 2] = 0.6
        self.assertEqual(guarded(p, phase)[0], -1.0)
        phase[0, 3] = np.nan
        self.assertEqual(guarded(p, phase)[0], 0.0)
        with self.assertRaises(ValueError):
            guarded(p, phase, -2.0)

    def test_plane_and_pins(self):
        v = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
        n = np.tile([0.0, 0, 1], (4, 1))
        t = faces(np.array([[0, 1, 2, 3]]))
        target = np.zeros(4)
        delta, err, _ = fit(self.lib, v, n, v[:, :2], t, target, 4, 0.1)
        np.testing.assert_array_equal(delta, 0)
        np.testing.assert_allclose(err, 0, atol=1e-7)
        target[1] = -1.0
        target = constrain(v, n, t, target)
        self.assertTrue(-1 < target[1] < 0)
        uv = 1.01 * v[:, :2]
        delta, err, log = fit(self.lib, v, n, uv, t, target, 12, 0.2)
        self.assertTrue(target[1] <= delta[1, 0] < 0.0)
        np.testing.assert_array_equal(delta[[0, 2, 3], 0], 0.0)
        self.assertLess(log[0], 0.2 * target[1] ** 2 + 0.0002)
        with self.assertRaises(ValueError):
            fit(self.lib, v, n, uv, t + 1, target, 12, 0.2)
        with self.assertRaises(ValueError):
            fit(self.lib, v, n, uv, t[:, ::-1], target, 12, 0.2)

    def test_diagonal_and_centroids(self):
        m = np.ones((3, 3), bool)
        ids = np.array([[0, 1, 3, 4], [1, 2, 4, 5], [3, 4, 6, 7], [4, 5, 7, 8]])
        new = reorder(ids, m, 4)
        self.assertEqual((faces(new) == 4).sum(), 8)
        y, x = np.indices(m.shape, dtype=float)
        xyz = np.stack([x, y, x * 0], -1)
        n = np.zeros_like(xyz)
        n[:, :, 2] = 1
        self.assertEqual(protect(None, xyz, n, m, 1.0, new, xyz.copy()), [0])

    def test_gradient(self):
        rng = np.random.default_rng(137)
        v = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.1]])
        tri = faces(np.array([[0, 1, 2, 3]]))
        c = differential(v, tri)
        z = v[:, 0] + 1j * v[:, 1] + rng.normal(size=4) * 0.01
        d = rng.normal(size=4) + 1j * rng.normal(size=4)
        for points in [z, z.conj()]:
            _, g = energy(points, tri, c, 4, 0.8)

            # Cancel the O(h^2) bias near the orientation barrier.
            def central(h, points=points):
                a = energy(points + h * d, tri, c, 4, 0.8)[0]
                b = energy(points - h * d, tri, c, 4, 0.8)[0]
                return (a - b) / (2 * h)

            derivative = (4 * central(5e-7) - central(1e-6)) / 3
            self.assertAlmostEqual(derivative, np.vdot(d, g).real, places=5)

    def test_pointwise(self):
        old = np.r_[np.ones(100), 20]
        new = np.r_[np.zeros(100), 21]
        self.assertFalse(comparison(old, new)["pass"])
        self.assertTrue(comparison(old, old)["pass"])


if __name__ == "__main__":
    unittest.main()
