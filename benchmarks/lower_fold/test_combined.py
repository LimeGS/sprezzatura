import unittest

import numpy as np

from combine import approve
from measure import evaluate
from refine import relax
from render import project


class Audit(unittest.TestCase):
    def test_guard(self):
        self.assertEqual(
            approve(
                np.array([1, 1, -1, 2]),
                np.array([0, 3, 0, 0]),
                np.full(4, 0.25),
                np.zeros(4),
                np.array([1, 1, 1, -1]),
            ).tolist(),
            [True, False, False, False],
        )

    def test_bands(self):
        y, x = np.mgrid[:29, :35]
        xyz = np.stack([x, y, np.sin(0.82 * x + 0.3 * y)], -1)
        mask = np.ones_like(y, dtype="u1")
        mask[9:13, 12:16] = 0
        uv = xyz[:, :, :2].copy()
        a = uv.copy()
        b = uv.copy()
        relax(xyz, mask, uv, a, rounds=3, rows=7)
        relax(xyz, mask, uv, b, rounds=3, rows=40)
        np.testing.assert_array_equal(a, b)
        self.assertLess(
            evaluate(xyz, mask, a)["rms_pct"], evaluate(xyz, mask)["rms_pct"]
        )
        self.assertEqual(evaluate(xyz, np.ones_like(mask), a)["flips"], 0)
        np.testing.assert_array_equal(a[mask == 0], uv[mask == 0])

    def test_triangles(self):
        y, x = np.mgrid[:29, :35]
        uv = np.stack((x, y), axis=-1)
        gray = np.uint8(x + 2 * y + 50)
        labels = np.where(y < 16, 0, 1 + (x > 17))
        image, a = project(uv, np.ones_like(x), gray, labels, np.zeros(3), 8)
        self.assertEqual(a["triangles"], 2 * 28 * 34)
        self.assertEqual(a["triangles_with_integer_sample"], 2 * 28 * 34)
        self.assertEqual(image[1, int(a["bounds"][0][0])], 50)
        self.assertEqual(image.max(), gray.max())
