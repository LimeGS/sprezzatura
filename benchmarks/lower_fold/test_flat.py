import unittest

import numpy as np

import flat as f


class Check(unittest.TestCase):
    def test_rotation(self):
        y, x = np.mgrid[:128, :128]
        for deg in (-20, 0, 12):
            a = np.deg2rad(deg)
            u = x * np.cos(a) + y * np.sin(a)
            v = y * np.cos(a) - x * np.sin(a)
            g = 110 + 48 * np.cos(0.53 * u) + 35 * np.cos(0.49 * v)
            z = f.spectrum(g)
            self.assertLess(abs(np.angle(z, deg=True) / 4 - deg), 2)
        self.assertEqual(f.spectrum(np.ones_like(x)), 0)

    def test_rigid(self):
        z = np.deg2rad(np.array([6.0, 11.0, 13.0, -15.0]))
        self.assertAlmostEqual(f.torsion(z)[0], f.torsion(z + 0.27)[0], places=7)
        self.assertLess(f.torsion(np.array([0.0, np.pi / 2]))[0], 1e-7)
        with self.assertRaises(ValueError):
            f.torsion(np.array([]))

    def test_plane(self):
        metric = np.broadcast_to(np.eye(2), (9, 10, 2, 2))
        d = f.fit(metric, np.zeros((9, 10), complex), np.ones((9, 10)))
        self.assertLess(np.max(abs(d)), 1.0e-9)

    def test_seam(self):
        z = np.ones((31, 36), complex)
        z[19:, :17] = np.exp(-1.4j)
        z[19:, 17:] = np.exp(0.8j)
        ids, cut = f.seams(z, np.ones(z.shape), np.ones(z.shape))
        self.assertEqual(len(np.unique(ids)), 3)
        self.assertEqual(ids.shape, z.shape)
        self.assertEqual(len(cut["rows"]), 36)
