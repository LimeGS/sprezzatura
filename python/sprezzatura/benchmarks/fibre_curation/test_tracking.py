"""Bidirectional propagation, axial orientation and matched control regressions."""

import unittest

import numpy as np
import recover
import recovery
import track
import tracking
import wsm
from detector import KEEP, REVIEW, UNKNOWN


class TrackingTests(unittest.TestCase):
    def setUp(self):
        z, y, x = np.ogrid[:72, :72, :72]
        self.ct = np.rint(
            190
            * np.exp(-((z - 36) ** 2 + np.minimum((y - 24) ** 2, (y - 36) ** 2)) / 6)
            + 30
            + 0 * x
        ).astype("u1")
        self.path = np.column_stack(
            (np.full(49, 36.0), np.full(49, 24.0), np.arange(12, 61))
        )
        self.phase = np.zeros(49)
        self.normal = np.tile([1.0, 0.0, 0.0], (49, 1))

    def check_path(self, points):
        return tracking.measure(
            self.ct,
            30.0,
            30.0,
            points,
            np.array([24]),
            self.normal,
            np.ones(49),
            self.phase,
            (wsm.sample(self.ct, points) - 30) / 30,
        )

    def test_tube_and_gradual_transfer_in_both_directions(self):
        both = np.vstack((self.path, self.path + [0.0, 12.0, 0.0]))
        joined = recover.gradual(both, 24, 73, 1)
        for direction in (1, -1):
            straight = self.check_path(self.path[::direction])
            self.assertTrue(straight.meeting.item() and straight.aligned.item())
            self.assertFalse(straight.conflict("joint").item())
            crossing = self.check_path(joined[::direction])
            self.assertTrue(crossing.conflict("joint").item())
            self.assertFalse(crossing.meeting.item())
            self.normal *= -1

    def test_local_reversal_is_not_forward_progress(self):
        path = self.path.copy()
        path[:, 2] = np.r_[np.arange(12, 32), np.arange(30, 20, -1), np.arange(22, 41)]
        for direction in (1, -1):
            result = self.check_path(path[::direction])
            self.assertTrue(result.supported.item())
            self.assertFalse(result.aligned.item())

    def test_ct_guides_the_arm_and_isotropic_texture_cannot_vote(self):
        args = (
            30.0,
            30.0,
            np.array([[36.0, 25.0, 18.0]]),
            np.array([[0.0, 0.0, 1.0]]),
            self.normal[:1],
            np.ones(1),
        )
        end, valid = tracking.advance(self.ct, *args)
        self.assertTrue(valid.item())
        self.assertLess(abs(end[0, 1] - 24.0), 1.0)
        # Bright constant CT cannot resolve orientation.
        self.ct.fill(160)
        self.assertFalse(self.check_path(self.path).aligned.item())
        self.ct.fill(0)
        self.assertFalse(self.check_path(self.path).supported.item())

    def test_borders_and_missing_support_abstain(self):
        np.testing.assert_array_equal(
            recovery.interior(np.array([0, 48, 97]), tracking.HALF), [72]
        )
        self.phase[-1] = np.nan
        self.assertFalse(self.check_path(self.path).assessed.item())
        self.phase[-1] = 0.0
        self.normal[8] = 0.0
        self.assertFalse(self.check_path(self.path).assessed.item())

    def test_review_precedence_and_conflict(self):
        evidence = tracking.Evidence.empty(6)
        evidence.assessed[:] = True
        evidence.supported[:] = True
        evidence.bend[:2] = True
        evidence.separated[1:3] = True
        evidence.meeting[3:] = True
        evidence.aligned[3:] = True
        before = np.array([KEEP, KEEP, KEEP, UNKNOWN, REVIEW, UNKNOWN], dtype="u1")
        mask = np.array([False] * 3 + [True, True, False])
        after = evidence.decide(before, mask, "joint")
        np.testing.assert_array_equal(
            after, [KEEP, UNKNOWN, KEEP, KEEP, REVIEW, UNKNOWN]
        )
        self.assertEqual(before[1], KEEP)

    def test_fixed_denominators_and_extended_paths(self):
        points = np.vstack([self.path, self.path + [0, 12, 0]])
        curves = dict(recover.transfers(points, 24, 73, 1, True))
        np.testing.assert_allclose(curves["gradual"][24], curves["extended"][24])
        self.assertFalse(np.allclose(curves["gradual"], curves["extended"]))
        a = {
            "cube": "A",
            "first_index": 1,
            "second_index": 2,
            "kind": "original",
            "tile": 1,
            "assessed": 1,
            "alert_after": 0,
            "track_assessed": 1,
            "track_supported": 1,
            "combined_keep": 1,
            "tracks_keep": 1,
            "orientation_keep": 1,
            "joint_keep": 1,
        }
        b = dict(a, kind="gradual", track_assessed=0, track_supported=0)
        c = dict(a, kind="extended", assessed=0)
        d = dict(a, kind="switched", tile=2)
        self.assertEqual(track.paired([a, b, c, d], "gradual")["matched"]["n"], 1)
        self.assertEqual(track.paired([a, b, c, d], "extended")["matched"]["n"], 0)
        self.assertEqual(
            track.paired([a, b, c, d], "switched")["all_same_tile"]["n"], 0
        )


if __name__ == "__main__":
    unittest.main()
