"""Regression cases for the recovery contract. Coordinates are in CT voxels."""

import unittest

import controls
import numpy as np
import recover
import recovery as rc
from detector import KEEP, REVIEW, UNKNOWN


def line(y=24, z=26, length=49):
    return np.column_stack(
        (np.full(length, z), np.full(length, y), np.arange(length))
    ).astype(float)


class RecoveryTests(unittest.TestCase):
    def test_consensus_excludes_both_participants_and_counts_trees(self):
        points = np.concatenate([line(y) for y in (24, 30, 37, 43)])
        offsets = np.arange(5) * 49
        trace = points[[18, 24, 30]][None]
        axis = np.array([[1, 0, 0]])
        for ids, expected in [
            ([1, 2, 3, 3], False),
            ([1, 2, 3, 2], False),
            ([1, 2, 3, 4], True),
        ]:
            neighbours = rc.Neighbours.build(
                points, offsets, np.array(ids), np.ones(len(points))
            )
            self.assertEqual(
                neighbours.follows(trace, axis, np.array([[1, 2]])).item(), expected
            )
            self.assertEqual(
                neighbours.follows(trace[:, ::-1], -axis, np.array([[1, 2]])).item(),
                expected,
            )

    def test_two_ordered_ridges_and_reversal(self):
        ct = np.zeros((64, 64, 64))
        ct[[26, 36]] = 4
        fixed = line()[[18, 24, 30]]
        jump = fixed.copy()
        jump[:, 0] = [26, 31, 36]
        paths = np.stack([fixed, jump, jump[::-1], jump])
        n = np.tile([1, 0, 0], (4, 1))
        paired, exchange = rc.track_surfaces(
            ct, 0, 1, paths, n, np.array([0.0, 1.0, 1.0, 0.0])
        )
        np.testing.assert_array_equal(paired, [True, False, False, False])
        np.testing.assert_array_equal(exchange, [False, True, True, False])
        ct[36] = 0
        self.assertFalse(
            any(x.any() for x in rc.track_surfaces(ct, 0, 1, paths, n, np.ones(4)))
        )

    def test_missing_phase_gap_and_chain_ends(self):
        np.testing.assert_array_equal(rc.interior(np.array([0, 24, 49]), 12), [36])
        points = line()
        ct = np.zeros((64, 64, 64))
        ct[[26, 36]] = 4
        normals = np.tile([1, 0, 0], (49, 1))
        phase, raw = np.zeros(49), np.ones(49)
        network = rc.Neighbours.build(points, np.array([0, 49]), np.array([1]), raw)

        def votes():
            return rc.evidence(
                np.array([24]),
                points,
                np.ones((49, 2)),
                network,
                ct,
                raw,
                0.0,
                1.0,
                np.ones(49),
                phase,
                normals,
            )[0].item()

        self.assertEqual(votes(), rc.CONTINUITY | rc.SURFACES)
        phase[12] = np.nan
        self.assertEqual(votes(), 0)
        phase[12] = 0
        raw[22:26] = -2
        self.assertEqual(votes(), 0)
        raw[:] = 1
        normals[18] = 0
        self.assertEqual(votes(), 0)

    def test_veto_precedence_and_conservation(self):
        base = np.array(
            [UNKNOWN, UNKNOWN, REVIEW, KEEP, KEEP] + [UNKNOWN] * 20, dtype="u1"
        )
        votes = np.full(len(base), 7, dtype="u1")
        votes[1] = rc.CONTINUITY
        detour = np.zeros(len(base), bool)
        detour[2:4] = True
        exchange = np.zeros_like(detour)
        exchange[[2, 19, 20]] = True
        self.assertEqual(rc.additions(base, exchange), [20])
        exchange[2] = False
        after = rc.apply(base, votes, exchange, detour)
        np.testing.assert_array_equal(after[:5], [KEEP, UNKNOWN, REVIEW, UNKNOWN, KEEP])
        np.testing.assert_array_equal(after[11:], REVIEW)
        self.assertEqual(after[10], KEEP)
        self.assertEqual(base[3], KEEP)

    def test_shortcut_and_gradual_controls(self):
        points = np.concatenate([line(), line(36)])
        i, j = 24, 73
        switched, original = controls.trial(points, i, j, 1)
        gradual = recover.gradual(points, i, j, 1)
        mid = np.array([24])
        np.testing.assert_allclose(gradual[mid], switched[mid])
        self.assertLessEqual(
            np.linalg.norm(np.diff(gradual, axis=0), axis=1).max(), 1.0001
        )
        self.assertTrue(rc.bends(original, mid)[0].item())
        for path in [switched, switched[::-1]]:
            smooth, detour = rc.bends(path, mid)
            self.assertFalse(smooth.item())
            self.assertTrue(detour.item())

    def test_control_window_and_pairing(self):
        row = {
            "cube": "A",
            "first_index": 1,
            "second_index": 2,
            "kind": "original",
            "tile": 0,
            "assessed": 1,
            "alert": 0,
        }
        veto = np.zeros(49, bool)
        veto[15] = True
        recover.compare_trial(
            row,
            np.ones(49),
            np.zeros(49),
            np.ones(49),
            np.zeros(49, "u1"),
            veto,
            np.zeros_like(veto),
        )
        self.assertEqual((row["alert_after"], row["combined_keep"]), (0, 1))
        other = dict(row, kind="switched", tile=1)
        self.assertEqual(recover.paired([row, other])["all_same_tile"]["n"], 0)
        other.update(tile=0, assessed=0)
        result = recover.paired([row, other])
        self.assertEqual(result["matched"]["n"], 0)
        self.assertEqual(result["all_same_tile"]["n"], 1)


if __name__ == "__main__":
    unittest.main()
