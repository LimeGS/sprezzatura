import unittest

import numpy as np

from join import split


class Join(unittest.TestCase):
    def setUp(self):
        self.xyz = np.array([[-1, 0, 0], [1, 0, 0], [-1, 1, 0], [1, 1, 0]], float)
        self.t = np.array([[0, 1, 2], [3, 2, 1]])
        xy = self.xyz[self.t, :2]
        self.uv = np.concatenate([xy, xy + np.arange(2)[:, None, None] * 10], axis=2)

    def test_charts_survive_shared_seam(self):
        p, t, src, uv, side, e, err = split(self.xyz, self.t, self.uv, 0)
        self.assertEqual((len(p), len(t), len(e)), (7, 6, 2))
        self.assertEqual(set(side), {0, 1})
        self.assertTrue(np.all(p[e, 0] == 0))
        np.testing.assert_allclose(p[t, :2], uv[:, :, :2])
        np.testing.assert_allclose(p[t, :2] + src[:, None, None] * 10, uv[:, :, 2:])
        self.assertLess(err, 1e-12)

    def test_reject_degenerate_or_unpaired(self):
        for k in [0, 1]:
            with self.assertRaises((ValueError, RuntimeError)):
                if k == 0:
                    split(self.xyz, self.t, self.uv * 0, 0)
                else:
                    split(
                        self.xyz, self.t.repeat(2, axis=0), self.uv.repeat(2, axis=0), 0
                    )
