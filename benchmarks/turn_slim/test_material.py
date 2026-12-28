"""Deterministic CPU checks for the material and continuous UV benchmarks."""

import unittest

import numpy as np
from fan_bound import grid
from free_uv import differential, objective, sobolev
from material_ablation import lattice, raster_uv, score


class MaterialTest(unittest.TestCase):
    def setUp(self):
        self.mask = np.ones((12, 17), bool)
        self.mask[:, 9] = False
        self.mask[2:5, 4:6] = False
        self.u = raster_uv(self.mask)
        self.x = self.u @ np.array([[1.0, 0, 0], [0, 0.8, 0.6]])
        self.x[:, 10:] += 100
        self.n = np.broadcast_to([0, -0.6, 0.8], self.x.shape)
        self.v, self.t = grid(self.x, self.mask)

    def test_lattice(self):
        for step in (4, 8, 12, 16, 20):
            y = lattice(self.x, self.mask, step, 0.5)
            np.testing.assert_allclose(y, self.x, atol=1e-10)
            result = score(y, self.u, self.t, self.n)
            self.assertEqual(result["over"], 0)
            self.assertEqual(result["triangles"], len(self.t))
            self.assertEqual(result["disagreements"], 0)
        self.x[1, 2, 0] += 5
        result = lattice(self.x, self.mask, 4, 0.5) - self.x
        self.assertAlmostEqual(np.linalg.norm(result, axis=2).max(), 0.5, places=10)
        self.assertTrue((result[~self.mask] == 0).all())

    def test_metric(self):
        with self.assertRaises(ArithmeticError):
            score(self.x, -self.u * [1, -1], self.t, self.n)
        shifted = self.u @ np.array([[1.0, 0.08], [0, 1.0]])
        self.assertGreater(score(self.x, shifted, self.t, self.n)["peak"], 0.04)

    def test_gradient(self):
        rng = np.random.default_rng(7)
        coef = differential(self.v, self.t)
        u = (self.u + 0.05 * rng.normal(size=self.u.shape)).copy().view(complex).ravel()
        d = rng.normal(size=u.shape) + 1j * rng.normal(size=u.shape)
        for power, scale in [(2, 0.4), (4, 0.5), (64, 0)]:
            _, g = objective(u, self.t, coef, power, scale)
            step = 1.0e-7
            a = objective(u + d * step, self.t, coef, power, scale)[0]
            b = objective(u - d * step, self.t, coef, power, scale)[0]
            np.testing.assert_allclose(
                (a - b) / (2 * step), np.vdot(d, g).real, rtol=1e-5, atol=1e-7
            )

    def test_preconditioner(self):
        apply = sobolev(self.mask.shape)
        rng = np.random.default_rng(3)
        a, b = rng.normal(size=(2, self.mask.size))
        self.assertAlmostEqual(apply(a) @ b, a @ apply(b), places=9)


if __name__ == "__main__":
    unittest.main()
