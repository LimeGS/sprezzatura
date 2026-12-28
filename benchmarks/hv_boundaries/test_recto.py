"""Small deterministic checks for the recto experiment."""

import unittest
from unittest.mock import patch

import numpy as np
from recto_geometry import bad_faces, bounds, guard, shape_stats, trace_shift
from recto_layers import (
    D,
    compress,
    eligible,
    features,
    forward_fit,
    gradient_edge,
    reference,
    simulate,
    train,
)
from recto_run import learn


def patch_data():
    x = np.full(len(D), 40.0)
    x[2:8] = 125.0
    x[12:19] = 140.0
    q = np.zeros((len(D), 2))
    q[13, 1] = 0.85
    q[17, 0] = 0.9
    return x, q


class RectoTests(unittest.TestCase):
    def test_reference(self):
        x, q = patch_data()
        r = reference(x, q)
        np.testing.assert_allclose(r[:4], [-3.5, -2, 2, 3.5])
        self.assertEqual(r[-1], 1)
        self.assertAlmostEqual(r[4], -3.6)
        self.assertIsNone(reference(np.full(31, 135.0), q))
        self.assertEqual(reference(x, q[:, ::-1])[-1], -1)

    def test_compression(self):
        x, q = patch_data()
        ref = np.array([reference(x, q)])
        z = compress(x[None], ref)[0]
        np.testing.assert_array_equal(z[12:], x[12:])
        np.testing.assert_array_equal(z[6:12], x[2:8])
        self.assertTrue(eligible(ref)[0])
        ref[0, 6] = 3
        self.assertFalse(eligible(ref)[0])
        with self.assertRaises(ValueError):
            compress(x[None], ref)

    def test_no_padding(self):
        x, q = patch_data()
        r = np.array([reference(x, q)])
        # A gap of four means the first used sample comes from index three.
        a = simulate(x[None], r, np.random.default_rng(4))
        x[:3] = 222
        b = simulate(x[None], r, np.random.default_rng(4))
        np.testing.assert_array_equal(features(a), features(b))

    def test_layers(self):
        x, q = patch_data()
        r = np.array([reference(x, q)] * 20)
        samples = np.tile(x, (20, 1))
        y = train(samples, r).predict(features(samples))
        self.assertTrue((np.diff(y, axis=1) > 0).all())
        self.assertTrue((np.diff(forward_fit(samples, y), axis=1) > 0).all())
        np.testing.assert_allclose(gradient_edge(samples, y[:, 0]), -3.5, atol=0.01)
        np.testing.assert_allclose(gradient_edge(samples * 0, y[:, 0]), y[:, 0])

    def test_split(self):
        with patch("recto_run.hold", [2100]), self.assertRaises(ValueError):
            learn(None, None)

    def test_trace_break(self):
        p = np.array([[0.0, 0.0, 0.0]])
        n = np.array([[0.0, 0.0, 1.0]])
        layer = np.array([[-2.0, -1.0, 1.0, 2.0]])
        lines = np.c_[np.ones(5), [1, 0, 0, 0, 0], np.arange(-2, 3), np.zeros((5, 2))]
        self.assertAlmostEqual(trace_shift(p, n, layer, lines)[0][0], 0.2)
        lines[2, 1] = 1
        self.assertFalse(trace_shift(p, n, layer, lines)[1][0])

    def test_winding(self):
        p = np.array([[6.0, 6.0, 6.0]])
        n = np.array([[0.0, 0.0, 1.0]])
        nodes = np.c_[p, n, p]
        w = np.indices((7, 7, 7))[0].astype(float) * 0.2
        lo, hi = bounds(nodes, w, np.zeros(3), 0.6)
        np.testing.assert_allclose([lo[0], hi[0]], [-3.5, 3.5])
        w[4, :, :] = 2.0
        self.assertLess(bounds(nodes, w, np.zeros(3), 0.6)[1][0], 2.0)

    def test_geometry(self):
        p = np.array([[2.0, 2.0, 4.0], [3.0, 2.0, 4.0], [2.0, 3.0, 4.0]])
        nodes = np.c_[p, np.tile([0.0, 0.0, 1.0], (3, 1)), p]
        f = np.array([[0, 1, 2]])
        valid = np.array([True, False, False])

        def run(v):
            return guard(
                nodes, f, valid, np.array([v]), np.zeros((5, 5, 5)), np.zeros(3), 0
            )

        verts, scale, initial = run(6.0)
        self.assertEqual(initial, 1)
        self.assertLess(scale[0], 1.0)
        self.assertFalse(bad_faces(shape_stats(p, f), verts, f).any())
        np.testing.assert_array_equal(verts[1:], p[1:])
        with self.assertRaises(ValueError):
            run(np.nan)


if __name__ == "__main__":
    unittest.main()
