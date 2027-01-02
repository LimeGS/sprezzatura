"""Regression checks for long-arm tracking and unchanged directed controls."""

import unittest

import controls
import multiscale as ms
import numpy as np
import recover
import scale_audit
import wsm
from detector import KEEP, REVIEW, UNKNOWN


def tube(y: float) -> np.ndarray:
    return np.column_stack((np.full(129, 32.0), np.full(129, y), np.arange(129.0)))


class MultiscaleTests(unittest.TestCase):
    def test_preserve_control_core_in_both_directions(self):
        for sign in (1, -1):
            points = np.vstack([tube(24), tube(36)[::sign]])
            i, j = 64, 193
            offsets = np.array([0, 129, 258])
            switched, original = controls.trial(points, i, j, sign)
            for kind, base in (
                ("original", original),
                ("switched", switched),
                *recover.transfers(points, i, j, sign, True),
            ):
                path, m = ms.extend(points, offsets, i, j, sign, kind)
                self.assertEqual(m, ms.LIMIT)
                np.testing.assert_array_equal(path[m - 24 : m + 25], base)
                self.assertTrue((np.diff(path[:, 2]) >= 0).all())
                self.assertLessEqual(
                    np.linalg.norm(np.diff(path, axis=0), axis=1).max(), 1.00001
                )

    def test_never_extend_past_an_open_end(self):
        points = np.vstack([tube(24), tube(36)])
        offsets = np.array([0, 129, 258])
        for kind in ("switched", "gradual", "extended", "original"):
            path, m = ms.extend(points, offsets, 24, 153, 1, kind)
            self.assertLess(m, ms.LIMIT)
            self.assertEqual(len(path), 2 * m + 1)
            self.assertGreaterEqual(path[:, 2].min(), 0.0)
            self.assertLessEqual(path[:, 1].max(), 36.0)
            self.assertTrue((np.diff(path[:, 2]) >= 0).all())

    def test_two_tracks_on_parallel_tubes_and_missing_phase(self):
        z, y, x = np.ogrid[:65, :65, :129]
        ct = np.rint(
            190
            * np.exp(-((z - 32) ** 2 + np.minimum((y - 24) ** 2, (y - 36) ** 2)) / 6)
            + 30
            + 0 * x
        ).astype("u1")
        points = np.vstack((tube(24), tube(36)))

        def check(p, broken=False):
            m = len(p) // 2
            phase = np.zeros(len(p))
            if broken:
                phase[m + 19] = np.nan
            return ms.evaluate(
                ct,
                30.0,
                30.0,
                p,
                np.array([m]),
                np.array([m]),
                np.tile([1.0, 0.0, 0.0], (len(p), 1)),
                np.ones(len(p)),
                phase,
                (wsm.sample(ct, p) - 30) / 30,
            )

        original = check(points[16:113])
        self.assertTrue(ms.repeated(original.meeting).item())
        self.assertFalse(original.conflict.item())
        for kind in ("gradual", "extended"):
            curve, _ = ms.extend(points, np.array([0, 129, 258]), 64, 193, 1, kind)
            forward, reverse = check(curve), check(curve[::-1])
            self.assertTrue(forward.conflict.item())
            for key, value in vars(forward).items():
                np.testing.assert_array_equal(value, getattr(reverse, key))
            self.assertEqual(check(curve, True).material.item(), 0)

    def test_overlapping_arms_and_different_predictions_cannot_corroborate(self):
        ev = ms.Evidence.empty(1)
        ev.separated[:] = ev.drift[:] = ev.bilateral[:] = 31
        p = np.zeros((1, 3))
        a = ms.Forecast(0, p, p + 10)
        ms.corroborate(ev, [a, ms.Forecast(1, p, p + 10)])
        self.assertEqual(ev.candidate.item(), 3)
        self.assertFalse(ev.conflict.item())
        ms.corroborate(ev, [a, ms.Forecast(2, p, p + 20)])
        self.assertFalse(ev.conflict.item())
        ms.corroborate(ev, [a, ms.Forecast(2, p, p + 10)])
        self.assertEqual(ev.conflict.item(), 5)

    def test_existing_conflict_locks_an_already_unknown_centre(self):
        ev = ms.Evidence.empty(2)
        ev.meeting[:] = 5
        status = ev.decide(
            np.array([UNKNOWN, UNKNOWN]), np.ones(2, bool), np.array([True, False])
        )
        np.testing.assert_array_equal(status, [UNKNOWN, KEEP])

    def test_veto_precedence_support_and_original_cohort(self):
        ev = ms.Evidence.empty(6)
        ev.meeting[:] = [3, 5, 5, 5, 5, 0]
        ev.conflict[5] = 5
        ev.separated[4] = 1
        old = np.array([UNKNOWN, UNKNOWN, UNKNOWN, REVIEW, UNKNOWN, KEEP])
        eligible = np.array([True, True, False, True, True, False])
        np.testing.assert_array_equal(
            ev.decide(old, eligible, np.zeros(6, bool)),
            [UNKNOWN, KEEP, UNKNOWN, REVIEW, UNKNOWN, UNKNOWN],
        )
        a = {
            "tile": 0,
            "assessed": 1,
            "ms_material": 0,
            "ms_candidate": 0,
            "ms_separated": 0,
            "ms_drift": 0,
            "ms_bilateral": 0,
            "joint_keep": 1,
            "ms_keep": 1,
        }
        pairs = [
            {"original": a, "gradual": dict(a, ms_keep=0)},
            {"original": a, "gradual": dict(a, tile=1)},
        ]
        sample = scale_audit.comparison(pairs, "gradual")["matched"]
        self.assertEqual(sample["n"], 1)
        self.assertEqual(sample["original"]["retained_without_two_tracks"], 1)
        self.assertEqual(sample["gradual"]["withdrawn"], 1)


if __name__ == "__main__":
    unittest.main()
