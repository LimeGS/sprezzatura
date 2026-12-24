"""Compare the installed verifier with an independent Fraction oracle."""

import math
import sys
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle import exact_residual_squared, sqrt_fraction
from sprezzatura import EngineError
from sprezzatura.exact import verify
from sprezzatura.restrict import StencilConstraints


class Exact(unittest.TestCase):
    def compare(self, gradients, weights, spacing, saved, fixed, rows=None, rtol=1e-7):
        def squared(x):
            return exact_residual_squared(gradients, weights, spacing, x, fixed, rows)

        actual = squared(saved)
        reference = squared(np.nan_to_num(fixed))
        expected = (
            sqrt_fraction(actual),
            sqrt_fraction(reference),
            sqrt_fraction(actual / reference) if reference else None,
            actual <= Fraction(float(rtol)) ** 2 * reference,
            reference == 0,
        )
        result = verify(gradients, weights, spacing, saved, fixed, rows, rtol)
        self.assertEqual(result, expected)
        return result

    def test_consensus_and_anisotropic_edges(self):
        rng = np.random.default_rng(343)
        for shape in [(1, 4, 3), (3, 1, 5), (3, 2, 2)]:
            gradients = rng.normal(size=(*shape, 3))
            weights = rng.random(shape) + 0.125
            saved = rng.normal(size=shape)
            fixed = np.full(shape, np.nan)
            fixed.flat[[2, 5]] = [1.75, -0.25]
            labels = [91, 91, -1, 91, 2**60, 2**60, 42, 91]
            # Include a repeated slot, an empty row, a zero-weight member
            # and multiple groups sharing the same free node.
            rows = StencilConstraints(
                [[0, 0], [1, 0], [3, 1], [2, 3], [1, 2], [4, 3], [1, 5], [6, 3]],
                [[1.5, -0.5], [1, 1], [3, -2], [0, 0], [2, -1], [3, 2], [1, 2], [1, 0]],
                shape,
                weights=[1, 0.7, 0.25, 5, 1.1, 9, 8, 0],
                targets=rng.normal(size=8),
                groups=labels,
            )
            self.compare(gradients, weights, (0.1, 2, 1.5), saved, fixed, rows)

    def test_gradient_cancellation(self):
        shape = (2, 2, 4)
        big = 2.0**54
        gradients = np.zeros((*shape, 3))
        gradients[..., 0] = [0, 2, 2 * big, -2 * big]
        fixed = np.full(shape, np.nan)
        fixed[:, :, :2] = -big
        self.assertEqual(
            self.compare(
                gradients, np.ones(shape), (1, 1, 1), np.nan_to_num(fixed), fixed
            ),
            (2, 2, 1, False, False),
        )

    def test_rounding_cannot_decide_convergence(self):
        shape = (1, 1, 2)
        fixed = np.array([[[0.0, np.nan]]])
        for target, value, weight, tolerance, outcome in [
            (0, 0, 1, 1e-12, True),
            (0, 1, 1, 1e-12, False),
            (1, 0.5, 1, 0.5, True),
            (1, math.nextafter(0.5, 0), 1, 0.5, False),
            (math.ulp(0.0), 0, 0.5, math.ulp(0.0), False),
            (math.ulp(0.0), math.ulp(0.0), 1, math.ulp(0.0), True),
            (1e308, 0, 1e308, 0.75, False),
            (math.ulp(0.0), 1e308, 1, 1.0, False),
        ]:
            with self.subTest(target=target, value=value, weight=weight):
                result = self.compare(
                    np.full((*shape, 3), target),
                    np.full(shape, weight),
                    (1, 1, 1),
                    np.array([[[0, value]]]),
                    fixed,
                    rtol=tolerance,
                )
                self.assertEqual(result[3], outcome)

    def test_reject_invalid_shapes_and_data(self):
        shape = (1, 1, 2)
        target = np.ones((*shape, 3))
        saved = np.zeros(shape)
        fixed = np.full(shape, np.nan)
        with self.assertRaises(ValueError):
            verify(target, saved, (1, 1, 1), np.zeros((1, 1, 4097)), fixed, None, 1e-6)
        with self.assertRaises(ValueError):
            verify(
                target, saved, (1, 1, 1), saved, np.full(shape, math.inf), None, 1e-6
            )
        with self.assertRaisesRegex(EngineError, "weight"):
            verify(target, saved, (1, 1, 1), saved, fixed, None, 1e-6)
        with self.assertRaisesRegex(EngineError, "tolerance"):
            verify(target, np.ones(shape), (1, 1, 1), saved, fixed, None, 0)


if __name__ == "__main__":
    unittest.main()
