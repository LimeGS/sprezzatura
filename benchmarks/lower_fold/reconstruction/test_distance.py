"""Small independent brute-force checks for continuous surface distances."""

import unittest

import numpy as np

from distance import closest


def reference(points, faces, queries):
    # Solve each projection with least squares and also test the three segments.
    result = []
    for a, b, c in points[faces]:
        h = np.stack((b - a, c - a), axis=1)
        z = np.linalg.lstsq(h, (queries - a).T, rcond=None)[0].T
        inside = (z >= 0).all(1) & (z.sum(1) <= 1)
        value = np.where(
            inside, np.linalg.norm((queries - a) - z @ h.T, axis=1), np.inf
        )
        for start, end in ((a, b), (b, c), (c, a)):
            d = end - start
            v = queries - start
            if d @ d > 0:
                v = v - ((v @ d) / (d @ d)).clip(0, 1)[:, None] * d
            value = np.minimum(value, np.linalg.norm(v, axis=1))
        result.append(value)
    return np.stack(result, axis=1)


class TestDistance(unittest.TestCase):
    def test_foot_edge_corner(self):
        p = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        q = [[0.25, 0.5, 0.125], [1, 1, 0], [-3, -4, 0], [0.25, 0.25, 0]]
        d, t = closest(p, [[2, 1, 0]], q)
        np.testing.assert_allclose(d, [0.125, 2**-0.5, 5.0, 0.0])
        np.testing.assert_array_equal(t, [0, 0, 0, 0])

    def test_segments_points_and_exact_ties(self):
        p = [[0, 0, 0], [1, 0, 0], [4, 0, 0], [6, 0, 0]]
        f = [[0, 2, 1], [3, 3, 3], [0, 0, 2]] * 12
        d, t = closest(p, f, [[3, 0, 2], [6, 4, 3], [5, 0, 0], [0.25, 0, 0]])
        np.testing.assert_allclose(d, [2.0, 5.0, 1.0, 0.0])
        np.testing.assert_array_equal(t, [0, 1, 0, 0])

    def test_random_mesh(self):
        g = np.random.default_rng(451)
        for offset in [np.zeros(3), np.array([3000.0, 5100.0, 21670.0])]:
            pts = offset + g.normal(size=(192, 3)) * [6.0, 9.0, 0.05]
            faces = np.arange(len(pts)).reshape(-1, 3)
            q = offset + g.normal(size=(251, 3)) * [4.0, 7.0, 0.08]
            d, ids = closest(pts, faces[::-1], q[::2])
            truth = reference(pts, faces[::-1], q[::2])
            np.testing.assert_allclose(d, truth.min(1), atol=1.0e-10, rtol=1.0e-10)
            np.testing.assert_allclose(
                d, truth[np.arange(len(ids)), ids], atol=1.0e-10, rtol=1.0e-10
            )
            self.assertEqual(ids.dtype, np.int32)
            self.assertEqual(d.dtype, np.float64)

    def test_empty_queries_and_rejected_inputs(self):
        p = np.eye(3)
        d, ids = closest(p, [[0, 1, 2]], np.empty((0, 3)))
        self.assertEqual(len(d) + len(ids), 0)
        for t in [
            [[1, 2, -1]],
            [[0, 1, 3]],
            [[0, 0, 2**32]],
            [[0.5, 1, 2]],
            np.empty((0, 3), int),
        ]:
            with self.assertRaises(ValueError):
                closest(p, t, p)
        for a in [np.full_like(p, np.nan), p[:, :2]]:
            with self.assertRaises(ValueError):
                closest(p, [[0, 1, 2]], a)
