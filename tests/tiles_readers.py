"""Run in the installed science environment, separately from the stdlib checks."""

import unittest

import numpy as np

from tools.oracles.tiles_oracle import SHAPE, check_views


class TileReaders(unittest.TestCase):
    def test_observed_values_and_support(self):
        values = np.ones(SHAPE)
        stored = np.ones(SHAPE, bool)
        mask = stored.copy()
        mask[1, 1, 59] = False
        observed = values.copy()
        observed[~mask] = np.nan
        check_views(values, stored, observed, mask)
        for index, invalid in (
            (0, values[0]),
            (0, values.astype("f4")),
            (1, stored.astype("u1")),
            (2, np.zeros(SHAPE)),
            (2, observed[0]),
            (2, observed.astype("f4")),
            (3, mask.astype("u1")),
            (3, stored),
        ):
            inputs = [values, stored, observed, mask]
            inputs[index] = invalid
            with (
                self.subTest(index=index, shape=invalid.shape),
                self.assertRaises(ValueError),
            ):
                check_views(*inputs)
