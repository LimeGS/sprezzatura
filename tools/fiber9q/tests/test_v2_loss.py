"""V2 supervision invariants for physical BF16 batches and sparse labels."""

import math
import unittest

import torch
from fiber9q.data import collate
from fiber9q.v2_loss import DEFAULTS, _angle, objective

SHAPE = (6, 6, 6)


def example(*, empty=False, cross=False):
    family = torch.full(SHAPE, 255, dtype=torch.uint8)
    ids = torch.zeros(SHAPE, dtype=torch.int32)
    direction = torch.zeros(3, *SHAPE)
    offset = torch.zeros_like(direction)
    if not empty:
        family[1:, 2, 2] = 1
        ids[1:, 2, 2] = 1
        direction[2, 1:, 2, 2] = 1
        offset[0, 1:, 2, 2] = 0.25
    if cross:
        family[2, 2, 3] = 2
        ids[2, 2, 3] = 2
        direction[1, 2, 2, 3] = 1
    return {
        "instances": ids,
        "parent": ids,
        "semantic": family,
        "centre": ids > 0,
        "pu_exclude": torch.zeros(SHAPE, dtype=torch.bool),
        "direction": direction,
        "direction_valid": ids > 0,
        "offset": offset,
        "offset_valid": ids > 0,
    }


class V2Loss(unittest.TestCase):
    def test_angular_gradient_near_zero_and_sign_symmetry(self):
        raw = torch.tensor(
            [[[0.0, 1.0, 1.0, 0.0, 1.0e-9], [0.0] * 5, [0.0, 1.0, 0.0, 1.0, 1.0e-9]]],
            requires_grad=True,
        )
        axis = torch.zeros_like(raw)
        axis[:, 2] = 1
        loss = _angle(raw, axis)
        torch.testing.assert_close(loss, _angle(-raw, axis))
        torch.testing.assert_close(loss, _angle(raw, -axis))
        self.assertAlmostEqual(loss[0, 1].item(), math.radians(45 - 4), places=6)
        self.assertEqual(loss[0, 3], 0)
        loss.sum().backward()
        self.assertTrue(torch.isfinite(raw.grad).all())
        for i in (0, 2, 4):
            self.assertLess(raw.grad[0, 2, i], 0)

    def test_offset_keeps_xyz_sign_and_separates_tangential_error(self):
        batch = collate([example()])
        z = torch.zeros(1, 16, *SHAPE, requires_grad=True)
        loss, base = objective(z, batch, {})
        loss.backward()
        self.assertLess(z.grad[0, 7, 3, 2, 2], 0)
        self.assertEqual(z.grad[0, 8:10].abs().sum(), 0)
        fitted = torch.zeros_like(z)
        fitted[:, 7] = math.atanh(0.5)
        _, perfect = objective(fitted, batch, {})
        for name in ("offset_transverse", "offset_radial", "offset"):
            self.assertGreater(base[name], 0)
            self.assertEqual(perfect[name], 0)
        _, wrong = objective(-fitted, batch, {})
        self.assertGreater(wrong["offset_transverse"], base["offset_transverse"])
        self.assertEqual(wrong["offset_radial"], 0)
        fitted[:, 9] = math.atanh(0.5)
        _, shifted = objective(fitted, batch, {})
        self.assertEqual(shifted["offset_transverse"], 0)
        self.assertGreater(shifted["offset"], 0)

    def test_focal_edges_only_affect_labeled_negatives(self):
        batch = collate([example(cross=True)])
        pred = torch.zeros(1, 16, *SHAPE)
        pred[0, 12, 2, 2, 2] = 4
        pred.requires_grad_()
        loss, hard = objective(pred, batch, {})
        reference, _ = objective(pred, batch, {"hard_negative_weight": 0})
        _, easy = objective(-pred, batch, {})
        self.assertEqual(hard["negative_edges"], 1)
        self.assertEqual(hard["positive_edges"], 5)
        self.assertGreater(hard["hard_negative"], easy["hard_negative"])
        focused = torch.autograd.grad(loss, pred)[0]
        regular = torch.autograd.grad(reference, pred)[0]
        delta = focused - regular
        self.assertEqual(torch.count_nonzero(delta), 1)
        self.assertGreater(delta[0, 12, 2, 2, 2], 0)

    def test_family_confidence_and_survival_require_detection(self):
        batch = collate([example()])
        z = torch.zeros(1, 16, *SHAPE)
        z[:, 1] = z[:, 3] = z[:, 10:] = 10
        _, good = objective(z, batch, {})
        z[:, 0] = z[:, 1] + 20
        _, missing = objective(z, batch, {})
        self.assertGreater(missing["family_confidence"], good["family_confidence"])
        self.assertGreater(missing["connectivity"], good["connectivity"])
        self.assertEqual(missing["hard_negative"], 0)

    def test_unlabeled_censored_and_reviewed_sites(self):
        row = example(empty=True)
        z = torch.zeros(1, 16, *SHAPE, requires_grad=True)
        loss, _ = objective(z, collate([row]), {})
        self.assertEqual(loss, 0)
        loss.backward()
        self.assertEqual(z.grad.abs().sum(), 0)
        row = example()
        row["semantic"][0, 0, 0] = 0
        row["pu_exclude"][3, 2, 3] = True
        loss, stats = objective(z, collate([row]), {})
        loss.backward()
        self.assertEqual(stats["background"], 1)
        self.assertLess(z.grad[0, 0, 0, 0, 0], 0)
        self.assertEqual(z.grad[0, :, 3, 2, 3].abs().sum(), 0)

    def test_physical_batch_matches_single_patch_reductions(self):
        rows = [example(empty=True), example(), example(cross=True)]
        z = torch.randn(
            len(rows),
            16,
            *SHAPE,
            generator=torch.Generator().manual_seed(1),
            requires_grad=True,
        )
        value, stats = objective(z, collate(rows), DEFAULTS)
        self.assertTrue(
            all(s.ndim == 0 and not s.requires_grad for s in stats.values())
        )
        single = torch.stack(
            [
                objective(x, collate([r]), {})[0]
                for x, r in zip(z.chunk(len(rows)), rows, strict=True)
            ]
        ).mean()
        torch.testing.assert_close(value, single)
        torch.testing.assert_close(
            torch.autograd.grad(value, z), torch.autograd.grad(single, z)
        )

    def test_bf16_inputs_and_unsupported_options(self):
        z = torch.ones(1, 16, *SHAPE, dtype=torch.bfloat16, requires_grad=True)
        with torch.autocast("cpu", torch.bfloat16):
            loss, stats = objective(z, collate([example()]), {}, activations=[z.mean()])
        self.assertEqual(loss.dtype, torch.float32)
        self.assertEqual(stats["range"], 1)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        for cfg in (
            {"coverage": 0},
            {"direction_weight": float("nan")},
            {"unknown": 1},
            {"distill_weight": 1},
            {"consistency_weight": 1},
        ):
            with self.assertRaises(ValueError):
                objective(z, {}, cfg)
