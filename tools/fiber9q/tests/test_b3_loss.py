"""B3 supervises ranked human sites, local crest shape and longitudinal gaps."""

import unittest

import torch
from fiber9q import v2_loss
from fiber9q.b3.loss import DEFAULTS, _crest, _ranking, _weak_link, objective
from fiber9q.data import collate

SHAPE = (6, 6, 6)


def row(empty=False):
    semantic = torch.full(SHAPE, 255, dtype=torch.uint8)
    ids = torch.zeros(SHAPE, dtype=torch.int32)
    tangent = torch.zeros(3, *SHAPE)
    if not empty:
        ids[1:, 2, 2] = 1
        semantic[1:, 2, 2] = 1
        tangent[2, 1:, 2, 2] = 1
    return {
        "instances": ids,
        "parent": ids,
        "semantic": semantic,
        "centre": ids > 0,
        "pu_exclude": torch.zeros(SHAPE, dtype=torch.bool),
        "direction": tangent,
        "direction_valid": ids > 0,
        "offset": torch.zeros_like(tangent),
        "offset_valid": ids > 0,
    }


class B3Loss(unittest.TestCase):
    def test_density_reference_is_detached_and_excludes_censored_sites(self):
        r = row()
        r["pu_exclude"][0] = True
        score = torch.zeros(1, *SHAPE)
        score[0, 0] = 100
        score[0, 1, :3] = 3
        # 180 admissible voxels. The 18th highest score equals 3.
        score.requires_grad_()
        density, reviewed, pairs = _ranking(score, collate([r]), DEFAULTS)
        self.assertEqual(reviewed, 0)
        self.assertEqual(pairs, 0)
        self.assertGreater(density, 2)
        density.backward()
        self.assertEqual(score.grad[0, ~r["centre"]].abs().sum(), 0)
        self.assertLess(score.grad[0, 2, 2, 2], 0)
        # Only the top 17 are high. The reference now drops to 0.
        score = score.detach()
        score[0, 1, 0, 0] = 0
        self.assertLess(_ranking(score, collate([r]), DEFAULTS)[0], 1)

    def test_only_reviewed_negatives_receive_pairwise_ranking_pressure(self):
        r = row()
        r["semantic"][0] = 0
        score = torch.zeros(1, *SHAPE)
        score[0, 0] = torch.arange(36).view(6, 6)
        score[0, 1, 0, 0] = 100  # Unknown, even if highly ranked.
        score.requires_grad_()
        _, rank, pairs = _ranking(score, collate([r]), DEFAULTS)
        self.assertEqual(pairs, 16 * 5)
        rank.backward()
        self.assertGreater(score.grad[0, 0, 5, 5], 0)
        self.assertEqual(score.grad[0, 0, 0, 0], 0)
        self.assertEqual(score.grad[0, 1, 0, 0], 0)
        self.assertLess(score.grad[0, 2, 2, 2], 0)

    def test_crest_respects_xyz_offsets_and_unobserved_geometry(self):
        r = row()
        r["offset"][0, :, 2, 2] = 0.4
        p = torch.zeros(1, 3, *SHAPE, requires_grad=True)
        _crest(p, collate([r]), DEFAULTS).backward()
        self.assertGreater(p.grad[0, 1, 3, 2, 1], p.grad[0, 1, 3, 2, 3])
        self.assertEqual(p.grad[0, 2].abs().sum(), 0)
        r["pu_exclude"][3, 2, 3] = True
        r["centre"][3, 3, 2] = True
        r["semantic"][2, 2, 2] = 255
        r["direction_valid"][1, 2, 2] = False
        p.grad = None
        _crest(p, collate([r]), DEFAULTS).backward()
        self.assertEqual(p.grad[0, :, 3, 2, 3].abs().sum(), 0)
        self.assertEqual(p.grad[0, :, 3, 3, 2].abs().sum(), 0)
        self.assertEqual(p.grad[0, :, 2, 2, 2].abs().sum(), 0)
        self.assertEqual(p.grad[0, :, 1, 2, 2].abs().sum(), 0)

    def test_weak_links_recover_the_weaker_family_endpoint(self):
        r = row()
        batch = collate([r])
        self.assertEqual(batch["edge_index"].numel(), 5)  # Four short and one long.
        p = torch.full((1, 3, *SHAPE), -1.0)
        self.assertEqual(_weak_link(p, batch), 1)
        p[0, 1, 1, 2, 2] = -6
        p.requires_grad_()
        loss = _weak_link(p, batch)
        self.assertEqual(loss, 3)
        loss.backward()
        self.assertLess(p.grad[0, 1, 1, 2, 2], 0)
        self.assertEqual(p.grad[0, 2].abs().sum(), 0)
        batch["edge_sign"].fill_(-1)
        self.assertEqual(_weak_link(p, batch), 0)
        batch["edge_sign"].fill_(1)
        batch["semantic"].fill_(255)
        self.assertEqual(_weak_link(p, batch), 0)

    def test_batch_gradient_padding_and_empty_support(self):
        rows = [row(True), row(), row()]
        rows[2]["semantic"][0, 0, 0] = 0
        z = torch.randn(
            len(rows),
            16,
            *SHAPE,
            generator=torch.Generator().manual_seed(5),
            requires_grad=True,
        )
        loss, stats = objective(z, collate(rows), DEFAULTS)
        self.assertTrue(all(not x.ndim and not x.requires_grad for x in stats.values()))
        separate = [
            objective(x, collate([r]), {})[0]
            for x, r in zip(z.chunk(len(rows)), rows, strict=True)
        ]
        self.assertEqual(separate[0], 0)
        mean = torch.stack(separate).mean()
        torch.testing.assert_close(loss, mean)
        grad = torch.autograd.grad(loss, z)[0]
        torch.testing.assert_close(grad, torch.autograd.grad(mean, z)[0])
        self.assertEqual(grad[0].abs().sum(), 0)

    def test_disable_pu_and_reproduce_v2_by_ablation(self):
        rows = [row(), row()]
        rows[0]["semantic"][0, 0, 0] = 0
        batch = collate(rows)
        z = torch.randn(
            len(rows),
            16,
            *SHAPE,
            generator=torch.Generator().manual_seed(16),
            requires_grad=True,
        )
        loss, stats = objective(z, batch, {"pu_weight": 0})
        self.assertEqual(stats["density_rank"], 0)
        self.assertEqual(stats["crest"], 0)
        self.assertGreater(stats["rank_pairs"], 0)
        unknown = batch["semantic"] == 255
        grad = torch.autograd.grad(loss, z)[0]
        self.assertEqual(grad[:, :3].masked_select(unknown[:, None]).abs().sum(), 0)
        cfg = {
            **v2_loss.DEFAULTS,
            "density_rank_weight": 0.0,
            "reviewed_rank_weight": 0.0,
            "crest_weight": 0.0,
            "weak_link_weight": 0.0,
        }
        ablated, _ = objective(z, batch, cfg)
        reference, _ = v2_loss.objective(z, batch, {})
        torch.testing.assert_close(ablated, reference)
        torch.testing.assert_close(
            torch.autograd.grad(ablated, z), torch.autograd.grad(reference, z)
        )

    def test_precision_and_configuration(self):
        z = torch.zeros(1, 16, *SHAPE, dtype=torch.bfloat16, requires_grad=True)
        with torch.autocast("cpu", torch.bfloat16):
            loss, stats = objective(z, collate([row()]), {}, activations=[z.mean()])
        self.assertEqual(loss.dtype, torch.float32)
        self.assertEqual(stats["loss"], loss)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        for cfg in (
            {"density_share": 1.1},
            {"crest_weight": -1},
            {"unknown": 1},
            {"reviewed_rank_weight": float("nan")},
            {"coverage": 0},
        ):
            with self.assertRaises(ValueError):
                objective(z, {}, cfg)
