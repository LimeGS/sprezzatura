"""Collective motion, leakage, ordering and fixed-cohort regressions."""

import unittest

import bundle_audit as audit
import bundles as b
import check_bundles
import numpy as np
from detector import KEEP, REVIEW, UNKNOWN
from test_multiscale import tube


def fixture(ids=(1, 2, 3, 4, 5), bend=False):
    target = tube(32)
    if bend:
        target[:, 1] += 5 * np.cos(np.arange(len(target)) / 17)
    points = np.vstack([target + [0, 3 * k, 0] for k in range(len(ids))])
    bank = b.Bank.build(points, np.arange(len(ids) + 1) * len(target), np.array(ids))
    path = target[64 + b.STATIONS]
    return (
        bank,
        path,
        b.Samples(np.ones(len(points)), np.ones(len(points)), np.zeros(len(points))),
    )


def change(path):
    switched = path.copy()
    switched[:, 1] += [0, 0, 5, 10, 10]
    return switched


def score(bank, path, field):
    return b.follow(bank, path[None], np.array([[1, 2]]), field, np.array([0.0]))


class BundleTests(unittest.TestCase):
    def test_rotated_crop_masks_outside_samples_before_scoring(self):
        grid = np.indices((96, 96, 96), dtype="f")[2]
        origin = np.array([3, 10, 5])
        sites = origin + np.array([[79.5, 79.5, 79.5], [80, 80, -1], [80, 180, 80]])
        sampled = check_bundles.sample(grid, sites, origin)
        self.assertEqual(sampled[0], 47.5)
        self.assertTrue(np.isnan(sampled[1:]).all())

    def test_bend_and_continuous_drift_preserve_the_trace(self):
        bank, path, field = fixture(bend=True)
        ev = score(bank, path, field)
        self.assertTrue(ev.assessed().item())
        self.assertFalse(ev.conflict().item())
        drift = path.copy()
        drift[:, 1] += np.arange(5) * 4
        self.assertFalse(score(bank, drift, field).conflict().item())

    def test_switch_reversal_and_source_exclusions(self):
        bank, path, field = fixture()
        switched = change(path)
        ev = score(bank, switched, field)
        self.assertTrue(ev.conflict().item())
        self.assertEqual(ev.votes.item(), 3)
        reverse = b.Bank.build(
            bank.points[::-1], np.arange(6) * 129, np.arange(5, 0, -1)
        )
        backwards = score(reverse, switched[::-1], field)
        for key, x in vars(ev).items():
            np.testing.assert_array_equal(x, getattr(backwards, key))
        for tree_ids in [(1, 2, 3, 3, 3), (1, 1, 2, 2, 2)]:
            bank, path, field = fixture(tree_ids)
            ev = score(bank, change(path), field)
            self.assertLessEqual(ev.neighbours.item(), 1)
            self.assertFalse(ev.assessed().item())

    def test_equidistant_branches_abstain_under_full_reversal(self):
        target = change(tube(32)[64 + b.STATIONS])
        target[:, 2] = [33, 49, 64, 79, 95]
        slope = tube(40)
        slope[:, 1] += np.arange(-64, 65) * 0.28
        slope[:, 2] = np.arange(-64, 65) * 0.96 + 64
        pts = np.vstack([tube(34), slope, tube(43)])
        trees = np.array([3, 3, 4])
        ones = np.ones(len(pts))
        field = b.Samples(ones, ones, ones * 0)
        for direction in (1, -1):
            bank = b.Bank.build(
                pts[::direction], np.arange(4) * 129, trees[::direction]
            )
            ev = score(bank, target[::direction], field)
            self.assertEqual(ev.neighbours.item(), 1)
            self.assertFalse(ev.assessed().item())
            self.assertFalse(ev.conflict().item())

    def test_two_near_or_three_wider_neighbours(self):
        bank, path, field = fixture()
        switched = change(path)
        field.phase[:] = 0.75
        self.assertTrue(score(bank, switched, field).conflict().item())
        field.z[-129:] = -1
        pair = score(bank, switched, field)
        self.assertFalse(pair.conflict().item())
        self.assertTrue(pair.wide_conflict.item())
        field.phase[:] = 0
        self.assertTrue(score(bank, switched, field).conflict().item())
        field.phase[-258:-129] = np.nan
        self.assertFalse(score(bank, switched, field).assessed().item())
        field.band[:] = 0
        self.assertEqual(score(bank, switched, field).neighbours.item(), 0)

    def test_local_disagreement_cannot_be_overruled_by_a_wider_group(self):
        bank, path, field = fixture((1, 2, 3, 4, 5, 6, 7, 8))
        pts = bank.points.copy()
        pts[2 * 129 : 3 * 129, 1] += np.linspace(-18, 18, 129)
        pts[3 * 129 : 4 * 129, 1] -= np.linspace(-18, 18, 129)
        mixed = b.Bank.build(pts, np.arange(9) * 129, np.arange(1, 9))
        field.phase[4 * 129 :] = 0.75
        ev = score(mixed, change(path), field)
        self.assertEqual(ev.local_neighbours.item(), 2)
        self.assertTrue(ev.strict_conflict.item())
        self.assertFalse(ev.assessed().item())
        self.assertFalse(ev.conflict().item())

    def test_round_local_station_not_global_index(self):
        source = tube(30)
        query = source[64 + b.STATIONS] + [0, 10, 0.5]
        for pad in (0, 1):
            points = np.vstack((source[:pad], source))
            ix = b.Bank.build(points, np.array([pad, len(points)]), np.array([3]))
            _, _, ids, _ = ix.match(
                query[None], np.array([[0, 0, 1]]), np.array([[1, 2]])
            )
            np.testing.assert_array_equal(ids[0] - pad, 64 + b.STATIONS)

    def test_missing_window_one_sided_motion_and_vetoes(self):
        bank, path, field = fixture()
        bad = path.copy()
        bad[:, 1] += [0, 0, 0, 10, 10]
        self.assertFalse(score(bank, bad, field).conflict().item())
        short = b.Bank.build(bank.points[:48], np.array([0, 48]), np.array([3]))
        self.assertFalse(score(short, path, field).assessed().item())
        ev = score(bank, change(path), field)
        old = np.array([KEEP, REVIEW, UNKNOWN])
        np.testing.assert_array_equal(
            ev.select([0, 0, 0]).decide(old), [UNKNOWN, REVIEW, UNKNOWN]
        )
        self.assertEqual(old[0], KEEP)

    def test_control_excludes_both_trees_and_retains_original_denominator(self):
        points = np.vstack([tube(20), tube(30)])
        trials = [
            {
                "first_index": i,
                "second_index": j,
                "kind": k,
                "tile": 1,
                "seg_keep": 1,
                "assessed": 1,
            }
            for i, j in ((64, 193), (193, 64))
            for k in ("original", "gradual", "extended", "switched")
        ]
        paths = list(
            audit.paths(points, np.array([0, 129, 258]), np.array([7, 9]), trials)
        )
        self.assertEqual(len(paths), 8)
        for row, _, ex in paths:
            np.testing.assert_array_equal(
                ex, [7, 9] if row["first_index"] == 64 else [9, 7]
            )
        audit.record(trials, [x[0] for x in paths], b.Evidence.empty(8))
        a, r = trials[:2]
        pairs = [
            {"original": a, "gradual": t}
            for t in (r, dict(r, assessed=0), dict(r, tile=2))
        ]
        results = audit.comparison(pairs, "gradual")
        self.assertEqual(results["matched"]["n"], 1)
        self.assertEqual(results["all_same_tile"]["n"], 2)
        self.assertEqual(results["matched"]["gradual"]["keep"], 1)


if __name__ == "__main__":
    unittest.main()
