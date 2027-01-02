"""Regression checks for complete paths, CT texture and fixed control pairs."""

import unittest

import controls
import multiscale
import numpy as np
import recover
import segment_audit as audit
from detector import KEEP, REVIEW, UNKNOWN
from segments import Evidence, Volume, arm, follow
from test_identity import fixture
from test_multiscale import tube


class SegmentTests(unittest.TestCase):
    def test_asymmetric_arms_preserve_every_control_and_stop_at_boundaries(self):
        for sign in (-1, 1):
            points = np.vstack((tube(24), tube(34)[::sign], tube(38)))
            offsets = np.array([0, 129, 258, 387])
            i, j = 48, 129 + (48 if sign == 1 else 80)
            bridge, original = controls.trial(points, i, j, sign)
            for kind, expected in (
                ("original", original),
                ("switched", bridge),
                *recover.transfers(points, i, j, sign, True),
            ):
                path, m = multiscale.segment(points, offsets, i, j, sign, kind)
                np.testing.assert_array_equal(path[m - 24 : m + 25], expected)
                crop, r = multiscale.extend(points, offsets, i, j, sign, kind)
                np.testing.assert_array_equal(crop, path[m - r : m + r + 1])
                self.assertLess(m, len(path) - 1 - m)
                self.assertLess(path[0, 2], 1.01)
                self.assertGreater(path[-1, 2], 126.99)
                self.assertLessEqual(path[:, 1].max(), 34)

    def test_far_end_changes_the_history_but_not_the_validation_arm(self):
        features = np.zeros((160, 3))
        features[0, 1] = 1
        left, near = arm(features, np.array([100]))
        self.assertGreater(left[0, 1], 0)
        np.testing.assert_array_equal(near, 0)
        features[80:91] = 1
        changed, near = arm(features, np.array([100]))
        np.testing.assert_array_equal(changed, left)
        self.assertTrue(near.any())

    def test_identical_tubes_directional_conflict_and_exact_reversal(self):
        field, original, _ = fixture()
        points = np.vstack((original, tube(34)))
        for kind in ("original", "gradual", "extended"):
            path, mid = multiscale.segment(
                points, np.array([0, 129, 258]), 64, 193, 1, kind
            )
            for radius in (1.5, 2.5, 3.5):
                volume = Volume(field.ct, 30, 30, radius)
                ix = np.arange(mid - 5, mid + 6)
                forward = follow(volume, path, ix)
                reverse = follow(volume, path[::-1], len(path) - 1 - ix)
                for key, values in vars(forward).items():
                    np.testing.assert_array_equal(values, getattr(reverse, key))
                if radius == 2.5:
                    self.assertEqual(forward.conflict()[5], kind != "original")
                    self.assertAlmostEqual(forward.appearance[5], 0, places=5)

    def test_flat_missing_and_short_segments_abstain(self):
        field, path, _ = fixture()
        ix = np.array([64])
        volume = Volume(field.ct, 30, 30)
        self.assertTrue(follow(volume, path, ix).assessed().item())
        self.assertFalse(follow(volume, path[:90], ix).assessed().item())
        clipped = path.copy()
        clipped[30, 1] = 1
        self.assertFalse(follow(volume, clipped, ix).assessed().item())
        field.ct[:, :, 58:71] = 50
        self.assertFalse(follow(volume, path, ix).assessed().item())
        field.ct.fill(50)
        self.assertFalse(follow(Volume.from_ct(field.ct), path, ix).assessed().item())

    def test_direction_requires_both_arms_and_never_overrides_previous_vetoes(self):
        ev = Evidence.empty(6)
        ev.gap[:] = 7
        ev.parallel[:] = 1
        ev.appearance[:] = 1
        ev.alignment[:4] = 0.15
        ev.direction[:3] = 0.1
        ev.direction[4:] = 0.12
        ev.gap[5] = 2
        ev.alignment[5] = 0.2
        before = np.array([KEEP, UNKNOWN, REVIEW, KEEP, KEEP, KEEP])
        np.testing.assert_array_equal(
            ev.decide(before), [UNKNOWN, UNKNOWN, REVIEW, KEEP, KEEP, KEEP]
        )
        self.assertEqual(before[0], KEEP)

    def test_support_never_redefines_matched_cohorts(self):
        original = {
            "tile": 1,
            "assessed": 1,
            "identity_keep": 1,
            "seg_assessed": 0,
            "seg_keep": 1,
            "seg_spatial": 0,
            "seg_texture": 0,
        }
        trial = dict(original, seg_assessed=1, seg_spatial=1, seg_texture=1, seg_keep=0)
        pairs = [
            {"original": original, "gradual": t}
            for t in (trial, dict(trial, assessed=0), dict(trial, tile=2))
        ]
        result = audit.comparison(pairs, "gradual")
        self.assertEqual(result["matched"]["n"], 1)
        self.assertEqual(result["all_same_tile"]["n"], 2)
        self.assertEqual(result["matched"]["gradual"]["withdrawn"], 1)
        self.assertEqual(result["matched"]["original"]["withdrawn"], 0)


if __name__ == "__main__":
    unittest.main()
