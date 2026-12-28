"""Run python benchmarks/turn_slim/test_recto_local.py."""

import contextlib
import io
import unittest

import numpy as np
from free_uv import differential
from recto_embedding import verify
from recto_local import improve
from recto_peak import score


class LocalTest(unittest.TestCase):
    def test_deterministic_and_injective(self):
        x = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
        )
        t = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        xyz = x.copy()
        faces = t.copy()
        initial = np.array([[0.0, 0.0], [5.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
        coeff = differential(x, t)

        def check(uv):
            return score(uv.view(complex).ravel(), t, coeff)

        runs = []
        for _ in range(2):
            uv = initial.copy()
            values = check(uv)
            old = values.max()
            with contextlib.redirect_stdout(io.StringIO()):
                history = improve(x, t, uv, values, 1.0, 5, 3)
            self.assertLess(history[-1], old)
            self.assertTrue((np.diff(history) <= 0).all())
            np.testing.assert_allclose(values, check(uv), atol=1e-12)
            self.assertFalse(verify(uv, t)["positive_area_overlap"])
            runs.append(uv)
        np.testing.assert_array_equal(runs[0], runs[1])
        np.testing.assert_array_equal(x, xyz)
        np.testing.assert_array_equal(t, faces)


if __name__ == "__main__":
    unittest.main()
