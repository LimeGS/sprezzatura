import unittest

import torch
from fiber9q.model import TINY, Fiber9Q, low


class ModelTest(unittest.TestCase):
    def test_policy(self):
        m = Fiber9Q(TINY)
        self.assertNotIn("stem", m.eligible())
        self.assertNotIn("refine", m.eligible())
        self.assertEqual(len(m.ops), len({op["id"] for op in m.ops}))
        for policy in (
            {"stem": low("fp8")},
            {"unknown": {}},
            {"head": {"precision": "fp8"}},
            {"down1": low("nvfp4")},
        ):
            with self.assertRaises(ValueError):
                m.program(policy)
        self.assertEqual(
            m.program({"head": {"precision": "bf16"}})[-1]["precision"], "bf16"
        )

    def test_forwards(self):
        m = Fiber9Q(TINY)
        x = torch.randn(1, 1, 16, 16, 16)
        for f in ("fp8", "nvfp4"):
            plan = {i: low(f) for i, formats in m.eligible().items() if f in formats}
            self.assertTrue(plan)
            a = m(x)
            self.assertEqual(tuple(a.shape), (1, 16, 16, 16, 16))
            torch.testing.assert_close(m(x, plan, mix=0), a)
            b = m(x, plan)
            self.assertGreater((a - b).abs().max().item(), 0)
            b.square().mean().backward()
            for p in m.parameters():
                self.assertEqual(p.dtype, torch.float32)
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_dimensions(self):
        with self.assertRaises(ValueError):
            Fiber9Q({**TINY, "widths": [8, 31]})
        with self.assertRaises(ValueError):
            Fiber9Q(TINY)(torch.zeros(1, 1, 17, 17, 17))
