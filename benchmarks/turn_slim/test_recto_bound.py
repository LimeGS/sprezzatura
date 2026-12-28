"""Run with python benchmarks/turn_slim/test_recto_bound.py."""

import unittest
from fractions import Fraction

import numpy as np
import recto_bound as rb
import recto_whole_bound as wb
import ring


class TestRectoBound(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((3, 3))
        self.xyz = np.stack([x, y, x * 0], -1).astype(float)
        self.mask = np.ones((3, 3), bool)
        self.mobile = np.zeros((3, 3), bool)

    def test_cone_all_diagonals(self):
        self.xyz[1, 1, 2] = 4
        report = rb.certificate(self.xyz, self.mask, 1, 1, self.mobile)
        self.assertTrue(report["excluded"])
        self.assertEqual(len(report["patterns"]), 16)
        self.assertEqual(report["patterns"][5]["degree"], 6)
        self.assertEqual(report["patterns"][15]["degree"], 8)
        self.assertTrue(rb.moving(self.xyz.reshape(-1, 3), Fraction(1, 4))["excluded"])

    def test_plane_is_feasible(self):
        report = rb.certificate(self.xyz, self.mask, 1, 1, bins=8)
        self.assertFalse(report["excluded"])
        self.assertFalse(rb.moving(self.xyz.reshape(-1, 3), Fraction(1, 4))["excluded"])

    def test_incident_faces(self):
        for pattern in range(16):
            ids = rb.link(pattern)
            self.assertEqual(len(ids), 4 + pattern.bit_count())
            self.assertEqual(len(set(ids)), len(ids))
            self.assertTrue({1, 5, 7, 3}.issubset(ids))
            self.assertNotIn(4, ids)
        self.assertEqual(rb.link(5), [1, 2, 5, 7, 6, 3])

    def test_reject_unsupported_data(self):
        for row, col in [(0, 0), (3, 3)]:
            with self.assertRaises(ValueError):
                rb.certificate(self.xyz, self.mask, row, col)
        self.mobile[2, 0] = True
        with self.assertRaises(ValueError):
            rb.certificate(self.xyz, self.mask, 1, 1, self.mobile)
        self.mask[0, 1] = False
        with self.assertRaises(ValueError):
            rb.certificate(self.xyz, self.mask, 1, 1)

    def test_ratio_bound_cannot_rule_out_a_witness(self):
        # A right cone with four unit horizontal rays and unit height
        # permits projection to XY followed by scale 1 + (2 - sqrt(3)).
        self.xyz[1, 1, 2] = 1
        points = self.xyz.reshape(-1, 3)[[4, *rb.link(0)]]
        for e, feasible in [(0.267, False), (0.269, True)]:
            total = rb.angle_sum(points, round(e * ring.D), 24)
            self.assertEqual(total >= rb.CIRCLE_LO, feasible)

    def test_disjoint(self):
        self.xyz[1, 1, 2] = 4
        blocks = np.tile(self.xyz, (1, 2, 1))
        mask = np.ones((3, 6), bool)
        fixed = np.zeros(mask.sum())
        self.assertEqual(rb.disjoint(blocks, mask, fixed)["count"], 2)
        fixed[10] = 1
        self.assertEqual(rb.disjoint(blocks, mask, fixed)["count"], 1)
        self.assertEqual(rb.disjoint(blocks, mask, mask)["count"], 0)

    def test_whole_turn_stencil(self):
        tri = np.array(
            [
                [3, 0, 1],
                [3, 1, 4],
                [4, 1, 2],
                [4, 2, 5],
                [6, 3, 4],
                [6, 4, 7],
                [7, 4, 5],
                [7, 5, 8],
            ]
        )
        np.testing.assert_array_equal(wb.stencil(tri, 4), np.arange(9))
        with self.assertRaises(ValueError):
            wb.stencil(tri[:-2], 4)
        tri[1, 1] = 5
        with self.assertRaises(ValueError):
            wb.stencil(tri, 4)

    def test_whole_turn_fixed_and_mobile(self):
        points = self.xyz.reshape(-1, 3)
        e = Fraction(1, 5)
        self.assertFalse(wb.fixed(points, e, 8)["excluded"])
        self.assertFalse(wb.relaxed(points, Fraction(1, 10), e)["excluded"])
        points[4, 2] = 5
        self.assertTrue(wb.fixed(points, e, 8)["excluded"])
        self.assertTrue(wb.relaxed(points, Fraction(1, 10), e)["excluded"])

    def test_intervals_cover(self):
        for e in (1, ring.D // 2, ring.D - 1):
            q = rb.partition(e, 16)
            self.assertEqual(q[0], (ring.D - e) * ring.S)
            self.assertEqual(q[-1], (ring.D + e) * ring.S)
            self.assertEqual(q, sorted(set(q)))


if __name__ == "__main__":
    unittest.main()
