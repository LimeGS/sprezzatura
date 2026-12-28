"""Tests for directed peer distances with static and mobile endpoints."""

import unittest

import numpy as np

if __package__:
    from . import clearance as c
else:
    import clearance as c


def points(x):
    return np.column_stack((x, np.zeros((len(x), 2)))).astype(float)


class ClearanceTest(unittest.TestCase):
    def test_static_anchor_crossed(self):
        a = points([0, 5, 90])
        b = points([7, 95])
        shifted = points([6, 105])
        v = c.check(a, a, b, shifted)
        self.assertEqual(v["new_count"], 1)
        self.assertEqual(v["new_static_count"], 1)
        self.assertEqual(v["fixed_count"], 1)
        self.assertEqual(v["new"][0]["anchor_index"], 0)
        self.assertEqual(v["new"][0]["before"], 7)
        self.assertEqual(v["new"][0]["after"], 6)

    def test_agreement_with_bruteforce(self):
        rng = np.random.default_rng(241)
        p, q = [rng.random((k, 3)) * 80 for k in [840, 711]]
        a, b = p.copy(), q.copy()
        a[:20] += rng.normal(size=(20, 3)) * 6
        b[:35] += rng.normal(size=(35, 3)) * 6
        info = c.check(p, a, q, b)
        d0 = np.linalg.norm(p[:, None] - q, axis=2).min(1)
        d1 = np.linalg.norm(a[:, None] - b, axis=2).min(1)
        self.assertEqual(info["new_count"], int(((d0 >= 7) & (d1 < 7)).sum()))
        self.assertEqual(info["fixed_count"], int(((d0 < 7) & (d1 >= 7)).sum()))
        self.assertEqual(
            [k["anchor_index"] for k in info["new"]],
            np.flatnonzero((d0 >= 7) & (d1 < 7)).tolist(),
        )
