"""Synthetic and cohort regressions for the competing identity audit."""

import unittest

import check_identity
import identity as ident
import identity_audit as audit
import multiscale as ms
import numpy as np
from detector import KEEP, REVIEW, UNKNOWN
from test_multiscale import tube


def fixture():
    z, y, x = np.ogrid[:65, :65, :129]
    d2 = (z - 32) ** 2 + np.minimum((y - 24) ** 2, (y - 34) ** 2)
    ct = np.rint(30 + 190 * np.exp(-d2 / 6) + 0 * x).astype("u1")
    phase = np.zeros((129,) * 3, "f")
    field = ident.Field(ct, 30.0, 30.0, np.zeros(3), 129, 1 - phase, phase)
    points = np.vstack([tube(24), tube(34)])
    switch, _ = ms.extend(points, np.array([0, 129, 258]), 64, 193, 1, "gradual")
    return field, points[:129], switch


def measure(field, path, margin=None):
    mid = len(path) // 2
    return ident.solve(field, path, np.array([mid]), np.array([margin or mid]))


class IdentityTests(unittest.TestCase):
    def test_keep_a_costlier_partial_path_until_the_end(self):
        cost = np.array([[[[0, 1], [0, 0], [8, 0]]]], float)
        edge = np.array([[[[[0, 4], [4, 0]], [[0, 4], [4, 0]]]]], float)
        self.assertAlmostEqual(ident.minimum(cost, edge).item(), 1 / 3)
        with self.assertRaises(ValueError):
            ident.minimum(cost, edge[:, 0])

    def test_switch_and_original_in_both_directions(self):
        field, original, switch = fixture()
        for path, expected in ((original, False), (switch, True)):
            forward, backward = measure(field, path), measure(field, path[::-1])
            self.assertEqual(forward.conflict().item(), expected)
            self.assertEqual(backward.conflict().item(), expected)
            for key, scores in vars(forward).items():
                np.testing.assert_allclose(scores, getattr(backward, key), atol=1e-6)

    def test_reversal_at_the_image_threshold_is_bit_exact(self):
        field, _, path = fixture()
        field.ct.fill(70)
        field.band.fill(0.5)
        field.phase[:] = 0.01800001 * np.arange(129)[None, :, None]
        forward, reverse = measure(field, path), measure(field, path[::-1])
        self.assertAlmostEqual(forward.image[0, 1], ident.IMAGE_MARGIN, places=6)
        np.testing.assert_array_equal(forward.image, reverse.image)
        np.testing.assert_array_equal(forward.margin, reverse.margin)
        np.testing.assert_array_equal(forward.conflict(), reverse.conflict())

    def test_ties_short_context_missing_tile_and_one_missing_fibre_abstain(self):
        field, _, switch = fixture()
        self.assertFalse(measure(field, switch, 20).conflict().item())
        field.origin[2] = 64
        self.assertTrue(np.isnan(measure(field, switch).margin).all())
        field.origin[:] = 0
        field.band.fill(0)
        self.assertFalse(measure(field, switch).conflict().item())
        field.band.fill(1)
        field.ct[:, 32:, :64] = 0
        self.assertFalse(measure(field, switch).conflict().item())
        field.ct.fill(70)
        tie = measure(field, switch)
        np.testing.assert_array_equal(tie.image, 0)
        self.assertFalse(tie.conflict().item())

    def test_both_scores_two_radii_and_existing_vetoes(self):
        ev = ident.Evidence.empty(5)
        ev.margin[:, :2] = 1
        ev.image[:3, :2] = 1
        ev.image[3, 1:] = 1
        before = np.array([KEEP, REVIEW, UNKNOWN, KEEP, KEEP])
        np.testing.assert_array_equal(
            ev.decide(before), [UNKNOWN, REVIEW, UNKNOWN, KEEP, KEEP]
        )
        self.assertEqual(before[0], KEEP)

    def test_freeze_the_previous_cohort_before_scoring(self):
        a = {
            "tile": 2,
            "assessed": 1,
            "ms_keep": 1,
            "identity_keep": 1,
            "wins": 0,
            "ms_separated": 0,
            "supported": 0,
        }
        b = dict(
            a,
            base_keep=0,
            combined_keep=1,
            identity_keep=0,
            wins=2,
            supported=2,
            ms_separated=1,
        )
        pair = {"original": a, "gradual": b}
        unsupported = {"original": a, "gradual": dict(b, assessed=0)}
        moved = {"original": a, "gradual": dict(b, tile=3)}
        self.assertTrue(audit.pending(pair))
        self.assertFalse(audit.pending(unsupported))
        self.assertFalse(audit.pending(moved))
        result = audit.comparison([pair, unsupported, moved], "gradual")
        self.assertEqual(result["matched"]["n"], 1)
        self.assertEqual(result["all_same_tile"]["n"], 2)
        self.assertEqual(result["matched"]["gradual"]["withdrawn"], 1)
        self.assertEqual(result["matched"]["original"]["withdrawn"], 0)

    def test_native_sample_respects_chain_boundaries(self):
        labels = {
            "offsets": np.array([0, 56, 110]),
            "local_zyx": np.arange(110),
            "removed": np.arange(110) == 28,
            "status": np.ones(110),
            "assessed": np.arange(110) == 80,
        }
        selected = list(check_identity.sample_paths(labels, 0))
        self.assertEqual([x[1] for x in selected], [28, 80])
        np.testing.assert_array_equal(selected[0][2], np.arange(1, 56))
        np.testing.assert_array_equal(selected[1][2], np.arange(56, 105))


if __name__ == "__main__":
    unittest.main()
