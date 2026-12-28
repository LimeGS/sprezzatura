import unittest

import numpy as np

from audit24 import support
from experiment24 import ct_update
from surface24 import contour, topology


class Ramp:
    def __init__(self, bright):
        self.bright = bright

    def intensity(self, p, parity):
        self.parity = parity
        return np.where(self.bright, 175 * np.exp(-0.1 * (p[..., 0] - 6) ** 2), 0.0)


class TestReconstruction(unittest.TestCase):
    def setUp(self):
        self.points = np.moveaxis(np.indices((9, 5, 6)), 0, -1) * 2.0
        self.v = self.points[..., 0] / 8.0 - 1.37

    def test_two_planes(self):
        for level in [0, -1]:
            p, t = contour(self.v, np.zeros(3), 2, level)
            np.testing.assert_allclose(p[:, 0], 8 * (level + 1.37))
            a, b, c = p[t].transpose(1, 0, 2)
            n = np.cross(b - a, c - a)
            self.assertTrue((n[:, 0] > 0).all())
            self.assertAlmostEqual(n[:, 0].sum() / 2, 80.0)
            _, rec = topology(p, t)
            self.assertEqual(rec["big"], [(len(p), 1)])
            for k in ("nonmanifold", "repeated_directed", "bad_boundary"):
                self.assertEqual(rec[k], 0)

    def test_no_support(self):
        np.testing.assert_array_equal(
            ct_update(Ramp(False), self.points, self.v), self.v
        )

    def test_limits(self):
        s = Ramp(True)
        updated = ct_update(s, self.points, self.v, 200)
        self.assertEqual(s.parity, 0)
        self.assertTrue(0 < abs(updated - self.v).max() <= 0.14000000001)
        for level in (0, -1):
            np.testing.assert_array_equal(self.v > level, updated > level)
            np.testing.assert_array_equal(
                contour(self.v, 0, 2, level)[1], contour(updated, 0, 2, level)[1]
            )

    def test_no_exact_ties_or_bad_fields(self):
        for x in [0, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                contour(np.full((3, 3, 3), x), 0, 1, 0)
        with self.assertRaises(ValueError):
            contour(self.v, 0, 1, -2)

    def test_quadrature(self):
        from experiment24 import CENTER

        m = Ramp(False)
        p = CENTER + np.eye(3)
        out = support(m, p, np.array([[0, 1, 2]]))
        self.assertEqual(out["80"], 0)
        self.assertEqual(m.parity, 1)

        class Constant:
            def intensity(self, points, parity):
                return np.full(points.shape[:-1], 80.0)

        above = support(Constant(), p, np.array([[0, 1, 2]]))
        self.assertAlmostEqual(above["80"], 1.0)
        self.assertEqual(above["90"], 0.0)


class TestSections(unittest.TestCase):
    def test_vertex_on_plane(self):
        from viewer24 import intersections

        q = np.array([[[-1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]])
        np.testing.assert_allclose(intersections(q, 0), [[[0.0, 0.0], [1.0, 1.0]]])
        self.assertEqual(intersections(q, 1).shape, (0, 2, 2))
