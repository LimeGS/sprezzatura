"""Independent checks of the native PHerc1447 paired adapter."""

import unittest

import numpy as np
from scipy.ndimage import gaussian_filter

from e24_apply import ct_bounds, paired
from experiment24 import Scan, ct_update


class Pair(unittest.TestCase):
    def test_axis_alignment(self):
        for i in range(1, 17):
            lo = np.array([64, 256, i * 256]) - 12
            hi = lo + [89, 281, 281]
            low, high = ct_bounds(
                lo, hi, [0, 4147.2, 0], [17.28] * 3, [0] * 3, [24297, 8343, 8343]
            )
            np.testing.assert_array_equal(low, 2 * lo + [0, 480, 0] - 24)
            self.assertEqual(low[-1] % 2, 0)
            self.assertTrue((high <= [24297, 8343, 8343]).all())
        with self.assertRaises(ValueError):
            ct_bounds(lo, hi, [0, 4147.1, 0], [17.28] * 3, [0] * 3, [24297, 8343, 8343])

    def test_whole_and_slabs(self):
        start = np.array([32, 140, 180])
        origin = (start[::-1] * 2 + [0, 480, 0] - 16) * 8.64
        turn = {"umbilicus": [[0, 0, 0], [0, 0, 50000]], "h": -1, "phase": 0}
        p = (
            np.moveaxis(np.indices((24, 15, 21)), 0, -1) * 2
            + start[::-1] * 2
            + [0, 480, 0]
        )
        theta = np.arctan2(p[..., 1], p[..., 0]) / (2 * np.pi)
        raw = (p[..., 0] - 384) * 0.048 - 0.55 + 0.02 * np.cos(p[..., 2] / 3.0)
        field = ((raw - 90 - theta) * 1.016).T.copy()
        scan = Scan.__new__(Scan)
        scan.ct = np.random.default_rng(23).integers(0, 198, (74, 62, 80), dtype="u1")
        scan.co = np.rint(origin / 8.64)
        ref = ct_update(scan, p, gaussian_filter(raw, 1.0))
        trial, info = paired(field, start, scan.ct, origin, turn, 1.016)
        smoothed, ctrl = paired(
            field, start, scan.ct, origin, turn, 1.016, smooth_only=True
        )
        self.assertEqual(ctrl["adjusted"], 0)
        np.testing.assert_allclose(
            smoothed.T / 1.016 + 90 + theta,
            gaussian_filter(raw, 1.0),
            rtol=0,
            atol=5e-11,
        )
        self.assertGreater(info["adjusted"], 0)
        np.testing.assert_allclose(
            trial.T / 1.016 + 90 + theta, ref, rtol=0, atol=5e-11
        )
        with self.assertRaises(ValueError):
            paired(field, start, scan.ct, origin + [8.64, 0, 0], turn, 1.016)
        with self.assertRaises(ValueError):
            paired(field, start, scan.ct, origin, dict(turn, h=1), 1.016)


if __name__ == "__main__":
    unittest.main()
