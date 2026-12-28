"""Regression cases for the local surface experiment."""

import unittest

import numpy as np
from local_surface import (
    CENTER,
    HIDDEN,
    XY,
    D,
    bilateral,
    ct_interface,
    fit,
    reconstruct,
    signed_interfaces,
)


class Tests(unittest.TestCase):
    def test_void(self):
        a = np.full((6, len(D)), 120.0)
        a[0, 13:16] = 40
        a[1, 13] = 40
        a[2, 12:16] = 40
        a[2, 13] = np.nan
        a[3, 9:12] = 40
        a[3, 17:20] = 40
        a[4, 14:16] = 40
        a[4, 16] = 40
        a[4, 17] = np.nan
        a[5, 15:17] = 40
        b = ct_interface(a)
        self.assertEqual(b[0], 0)
        self.assertTrue(np.isnan(b[1:5]).all())
        self.assertEqual(b[5], 1.5)
        np.testing.assert_allclose(ct_interface(a[:, ::-1]), -b, equal_nan=True)

    def test_signed(self):
        v = np.where(D[None, :] < 0, 0.9, 0.05)
        h = 1 - v
        p, q = signed_interfaces(v, h)
        self.assertEqual(p[0], -0.5)
        self.assertTrue(np.isnan(q[0]))
        self.assertEqual(signed_interfaces(h, v)[1][0], -0.5)
        v[0, 13] = np.nan
        self.assertTrue(np.isnan(signed_interfaces(v, h)[0]).all())

    def test_mask(self):
        a = np.zeros((2, len(XY)))
        b = np.ones_like(a) * 3
        fitted = fit(a, b)
        self.assertTrue(np.all(fitted[:, CENTER] > 0))
        a[:, HIDDEN] = 6
        b[:, HIDDEN] = -6
        np.testing.assert_array_equal(fitted, fit(a, b))
        self.assertTrue(np.all(fit(a) == 0))

    def test_bilateral(self):
        a = np.full((64, 64, 64), 130.0)
        a[31:34] = 30
        p = np.array([[32.0, 32.0, 32.0]])
        n = np.array([[0.0, 0.0, 1.0]])
        self.assertEqual(bilateral(a, p, n)[0][0], 4)
        a[31:34, 30:35, 30:35] = 130
        self.assertEqual(bilateral(a, p, n)[0][0], 4)
        a[31:34, :, :33] = 130
        self.assertEqual(bilateral(a, p, n)[0][0], 0)

    def test_incomplete_flanks(self):
        a = np.full((64, 64, 64), 130.0)
        p = np.array([[32.0, 32.0, 11.0]])
        n = np.array([[0.0, 0.0, 1.0]])
        self.assertEqual(bilateral(a, p, n)[0][0], -1)

    def test_abstain(self):
        a = np.full((64, 64, 64), 130.0)
        q = np.zeros((*a.shape, 2))
        q[:32, ..., 0] = 1
        q[32:, ..., 1] = 1
        fitrow = reconstruct(
            a, q, np.array([[32.0, 32.0, 32.0]]), np.array([[0.0, 0.0, 1.0]])
        )[0]
        self.assertTrue(np.isnan(fitrow[:3]).all())
        self.assertEqual(fitrow[3], 0)
        self.assertEqual(fitrow[4], 72)


if __name__ == "__main__":
    unittest.main()
