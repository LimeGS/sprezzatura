import unittest

import numpy as np

if __package__:
    from . import edge_check as edge
else:
    import edge_check as edge


class TestEdges(unittest.TestCase):
    def test_subvoxel_sign(self):
        p = 100 / (1 + np.exp(-(edge.T - 0.67) / 0.42))
        e, reason = edge.detect(np.stack([p, p[::-1], p * 0.01, p * np.nan]))
        self.assertLess(abs(e[0] - 0.67), 0.02)
        self.assertEqual(reason.tolist(), [0, 2, 2, 1])

    def test_competing_boundaries(self):
        p = 100 * ((edge.T > -2.0) & (edge.T < 0.0)) + 100 * (edge.T > 2.0)
        _, reason = edge.detect(p[None])
        self.assertEqual(reason[0], 4)

    def test_frozen_target(self):
        r = edge.score(
            np.array([0.75, -1.0, 0.0]),
            np.array([0, 0, 1]),
            np.array([0.25, -0.25, 0.50]),
        )
        self.assertEqual(r["common"], 2)
        self.assertEqual(r["before"]["mae"], 0.875)
        self.assertEqual(r["after"]["mae"], 0.625)

    def test_match(self):
        y, x = np.indices((6, 6))
        m = np.zeros(x.size, bool)
        m[[9, 10, 15, 16]] = True
        c = edge.match(y.ravel(), x.ravel(), m, np.arange(x.size))
        self.assertEqual(len(set(c)), 4)
        self.assertFalse(m[c].any())
