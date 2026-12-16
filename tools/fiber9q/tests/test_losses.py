"""Regression cases for sparse supervision and geometric transfer."""

import unittest

import torch
from fiber9 import losses as original
from fiber9.sparse import collate
from fiber9q.losses import DEFAULTS, objective, range_penalty

SHAPE = (6, 5, 7)


def row(empty=False):
    sem = torch.full(SHAPE, 255, dtype=torch.uint8)
    direction = torch.zeros(3, *SHAPE)
    offset = torch.zeros_like(direction)
    if not empty:
        sem[1:6, 2, 3] = 1
        sem[1, 2, 2] = 0
        direction[2, 1:6, 2, 3] = 1
        offset[0, 1:6, 2, 3] = 0.25
    centre = sem == 1
    return {
        "semantic": sem,
        "centre": centre,
        "direction": direction,
        "direction_valid": centre,
        "offset": offset,
        "offset_valid": centre,
        "instances": centre.int(),
        "parent": centre.int(),
        "pu_exclude": torch.zeros_like(centre),
    }


class Losses(unittest.TestCase):
    def test_fp32_total_original_task_and_detached_diagnostics(self):
        batch = collate([row()])
        z = torch.randn((1, 16, *SHAPE), generator=torch.Generator().manual_seed(123))
        z = z.bfloat16().requires_grad_()
        cfg = {**DEFAULTS, "distill_weight": 0.2}
        penalty = range_penalty(20 * z)
        teacher = torch.zeros_like(z, requires_grad=True)
        with torch.autocast("cpu", torch.bfloat16):
            total, stats = objective(
                z, batch, cfg, reference=z, teacher=teacher, activations=[penalty]
            )
        heads = {
            "seg": z[:, :3],
            "centre": z[:, 3:4],
            "direction": z[:, 4:7],
            "affinity": z[:, 10:16],
            "deep": [],
        }
        task, _ = original.objective(heads, batch, {**cfg, "geometry_weight": 0})
        self.assertEqual(total.dtype, torch.float32)
        self.assertTrue(
            all(x.ndim == 0 and not x.requires_grad for x in stats.values())
        )
        torch.testing.assert_close(stats["task"], task)
        self.assertEqual(stats["consistency"], 0)
        expected = task + sum(
            cfg[key + "_weight"] * stats[key]
            for key in ("geometry", "consistency", "distill", "range")
        )
        torch.testing.assert_close(expected, total)
        total.backward()
        self.assertIsNone(teacher.grad)
        self.assertTrue(torch.isfinite(z.grad).all())
        for section in (slice(0, 3), 3, slice(4, 7), slice(7, 10), slice(10, 16)):
            self.assertGreater(z.grad[:, section].abs().sum(), 0)

    def test_unknown_patch_is_silent_and_censored_voxels_are_protected(self):
        z = torch.zeros((1, 16, *SHAPE), requires_grad=True)
        total, _ = objective(
            z, collate([row(empty=True)]), {"distill_weight": 1}, teacher=z + 1
        )
        self.assertEqual(total, 0)
        total.backward()
        self.assertEqual(z.grad.abs().sum(), 0)
        data = row()
        data["pu_exclude"][2, 2, 4] = True
        loss, _ = objective(z, collate([data]), {})
        loss.backward()
        self.assertEqual(z.grad[0, :, 2, 2, 4].abs().sum(), 0)

    def test_ridge_and_offset_gradient_follow_xyz_trace_without_wrapping(self):
        batch = collate([row()])
        z = torch.zeros((1, 16, *SHAPE), requires_grad=True)
        loss, stats = objective(z, batch, {})
        baseline, _ = objective(z, batch, {"geometry_weight": 0})
        (loss - baseline).backward()
        self.assertGreater(stats["ridge"], 0)
        self.assertLess(z.grad[0, 7, 2, 2, 3], 0)
        self.assertEqual(z.grad[0, 8:10].abs().sum(), 0)
        self.assertLess(z.grad[0, 1, 2, 2, 4], 0)
        self.assertGreater(z.grad[0, 1, 2, 2, 2], 0)
        self.assertEqual(z.grad[0, :, 0].abs().sum(), 0)
        self.assertEqual(
            z.grad[0, :, 1, 2, 4].abs().sum(), 0
        )  # opposite neighbor reviewed
        _, strict = objective(z, batch, {"pu_weight": 0})
        self.assertEqual(strict["ridge"], 0)

    def test_edge_survival_depends_on_both_centres_and_distance_four(self):
        batch = collate([row()])
        z = torch.zeros((1, 16, *SHAPE))
        z[:, 1] = z[:, 3] = z[:, 10:16] = 10
        _, good = objective(z, batch, {})
        self.assertEqual(good["positive_edges"], 5)
        self.assertEqual(good["negative_edges"], 1)
        broken = z.clone()
        broken[0, 13, 1, 2, 3] = -10
        _, bad_link = objective(broken, batch, {})
        self.assertGreater(bad_link["connectivity"] - good["connectivity"], 0.19)
        z[0, 3, 5, 2, 3] = -10
        _, missing = objective(z, batch, {})
        self.assertGreater(missing["connectivity"] - good["connectivity"], 0.19)

    def test_worse_teacher_and_axis_flip_cannot_override_human_target(self):
        batch = collate([row()])
        z = torch.zeros((1, 16, *SHAPE))
        z[:, 6] = 1
        bad = z.clone()
        bad[:, 6] = -1  # same axial orientation
        bad[:, 1] = bad[:, 3] = bad[:, 7] = -4
        bad[:, 10:16] = -4
        bad[:, 2, 1:6, 2, 3] = 10  # high confidence in the wrong family
        bad[:, 1, 1, 2, 2] = bad[:, 3, 1, 2, 2] = 4  # contradict reviewed negative
        bad[:, 12, 1, 2, 2] = 4
        _, stats = objective(
            z, batch, {"distill_weight": 1, "pu_weight": 0}, teacher=bad, reference=bad
        )
        self.assertEqual(stats["distill"], 0)
        self.assertEqual(stats["consistency"], 0)
        better = z.clone()
        better[:, 7] = torch.atanh(torch.tensor(0.5))
        better.requires_grad_()
        z.requires_grad_()
        total, stats = objective(
            z, batch, {"distill_weight": 1}, teacher=better, reference=better
        )
        self.assertGreater(stats["distill"], 0)
        self.assertEqual(stats["distill"], stats["consistency"])
        baseline, _ = objective(z, batch, {})
        (total - baseline).backward()
        self.assertLess(z.grad[0, 7, 2, 2, 3], 0)
        self.assertIsNone(better.grad)

    def test_soft_reference_on_eligible_unknowns_only(self):
        data = row()
        z = torch.zeros((1, 16, *SHAPE), requires_grad=True)
        ref = torch.zeros_like(z)
        ref[0, 2, 3, 3, 3] = 4
        ref.requires_grad_()
        batch = collate([data])
        loss, stats = objective(
            z, batch, {"distill_weight": 1}, teacher=ref, reference=ref
        )
        self.assertEqual(stats["distill"], 0)
        self.assertGreater(stats["consistency"], 0)
        baseline, _ = objective(z, batch, {})
        (loss - baseline).backward()
        self.assertLess(z.grad[0, 2, 3, 3, 3], 0)
        self.assertIsNone(ref.grad)
        batch["pu_exclude"][0, 3, 3, 3] = True
        _, ignored = objective(z, batch, {}, reference=ref)
        self.assertEqual(ignored["consistency"], 0)

    def test_better_axis_transfers_despite_sign_and_poor_axis_is_ignored(self):
        batch = collate([row()])
        z = torch.zeros((1, 16, *SHAPE))
        z[:, 4] = z[:, 6] = 1
        z.requires_grad_()
        teacher = torch.zeros_like(z)
        teacher[:, 4] = -1
        _, bad = objective(z, batch, {"distill_weight": 1}, teacher=teacher)
        self.assertEqual(bad["distill"], 0)
        teacher[:, 4] = 0
        teacher[:, 6] = -1
        loss, stats = objective(z, batch, {"distill_weight": 1}, teacher=teacher)
        self.assertGreater(stats["distill"], 0)
        baseline, _ = objective(z, batch, {})
        (loss - baseline).backward()
        self.assertLess(z.grad[0, 6, 3, 2, 3], 0)
        self.assertGreater(z.grad[0, 4, 3, 2, 3], 0)

    def test_mixed_batch_padding_and_microbatch_gradients(self):
        rows = [row(empty=True), row()]
        batch = collate(rows)
        sites = torch.where(rows[1]["offset_valid"].flatten())[0]
        batch["offset_index"] = torch.stack((torch.zeros_like(sites), sites))
        batch["offset_sign"] = batch["offset_index"] > 0
        batch["centre_index"] = batch["offset_index"]
        batch["centre_sign"] = batch["offset_sign"]
        z = torch.randn(
            (2, 16, *SHAPE),
            generator=torch.Generator().manual_seed(2),
            requires_grad=True,
        )
        together, _ = objective(z, batch, {}, reference=-z)
        split = sum(
            objective(x, collate([r]), {}, reference=-x)[0] / 2
            for x, r in zip(z.chunk(2), rows, strict=True)
        )
        torch.testing.assert_close(together, split)
        torch.testing.assert_close(
            torch.autograd.grad(together, z), torch.autograd.grad(split, z)
        )

    def test_outlier_control_and_invalid_options(self):
        x = torch.ones((1, 32, 2, 2, 2))
        self.assertEqual(range_penalty(x), 0)
        x[0, 0, 0, 0, 0] = -10  # isolated channel, below the absolute threshold
        x.requires_grad_()
        range_penalty(x).backward()
        self.assertLess(x.grad[0, 0, 0, 0, 0], 0)
        self.assertEqual(x.grad[0, 1:].abs().sum(), 0)
        self.assertGreater(range_penalty(torch.full_like(x, 16)), 0)
        for cfg in (
            {"node": 1},
            {"coverage": 0},
            {"distill_weight": float("nan")},
            {"offset_weight": -1},
        ):
            with self.assertRaises(ValueError):
                objective(torch.empty((1, 16, *SHAPE)), {}, cfg)
