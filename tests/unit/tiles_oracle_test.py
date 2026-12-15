"""The comparison gate must work without installing scientific dependencies."""

import math
import unittest

from tools.oracles.tiles_oracle import IDS, check_seams, compare


class TileComparison(unittest.TestCase):
    def test_seam_summaries(self):
        pair = {"nodes": 2592, "p95_abs_dW": 0.002, "over_half_winding": 0}
        pairs = {"|".join(IDS): pair}
        seams = {"pairs": pairs, "worst_p95_abs_dW": 0.002}
        check_seams(seams, 0.002, 2592, 0.0018)
        for report, worst in (
            (seams | {"pairs": pairs | {"extra": pair}}, 0.002),
            (seams | {"worst_p95_abs_dW": 0.003}, 0.002),
            (seams, 0.003),
            (seams | {"worst_p95_abs_dW": 0.003}, 0.003),
        ):
            with (
                self.subTest(report=report, worst=worst),
                self.assertRaises(ValueError),
            ):
                check_seams(report, worst, 2592, 0.0018)

    def test_contract(self):
        before = {
            "signs": {"A": 1, "B": -1},
            "seams": {"pairs": {"A|B": {"nodes": 2592}}, "worst_p95_abs_dW": 0.002},
            "observed_nodes": 10367,
            "stored_nodes": 10368,
            "geometry": {"sheet_step": 1},
            "payloads": {"0-0-0": {"observed.npy": "original"}},
            "coefficients": [0.25, 0.01, 0, 0, -0.25, -0.01, 0, 0],
            "levels": [0.25, 1.25],
            "phase_offset": 0.25,
        }
        compare(before, before | {"phase_offset": 0.250000001})
        for key, value in (
            ("signs", {"A": 1, "B": 1}),
            ("seams", before["seams"] | {"pairs": {"A|B": {"nodes": 2591}}}),
            ("observed_nodes", 10368),
            ("stored_nodes", 10367),
            ("geometry", {"sheet_step": 2}),
            ("payloads", {"0-0-0": {"observed.npy": "shifted"}}),
            ("coefficients", [0.25, 0, 0, 0, -0.25, -0.01, 0, 0]),
            ("coefficients", [0, 0.01, 0, 0, -0.25, -0.01, 0, 0]),
            ("levels", [0.25]),
            ("levels", [0.25, math.nan]),
            ("phase_offset", math.inf),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(before, before | {key: value})
