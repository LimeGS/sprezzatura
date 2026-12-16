"""Numerical contract tests independent of the packing implementation."""

import itertools
import math
import unittest

import torch
from fiber9q.quant import conv, pack_weight, schedule
from torch.nn import functional as F


def profile(fmt, **kwargs):
    return {"weights": fmt, "activations": fmt, **kwargs}


def bf(x):
    return x.bfloat16().float()


def decode8(i):
    # Positive finite E4M3, including the subnormal range.
    e, m = divmod(i, 8)
    return (1 + m / 8) * 2 ** (e - 7) if e else m / 512


class Packing(unittest.TestCase):
    def test_e4_exhaustive_roundtrip_midpoints_and_saturation(self):
        values = [decode8(i) for i in range(127)]
        ties = [(x + y) / 2 for x, y in itertools.pairwise(values)]
        inputs = values + ties + [896.0, 0.0, -0.0]
        codes = [*range(127)] + [i + i % 2 for i in range(126)] + [126, 0, 128]
        w = torch.tensor(inputs).repeat(8, 1)
        w[1::2].neg_()
        p = pack_weight(w, profile("fp8", weight_clip=0.5))
        self.assertEqual(p["codes"].tolist(), [codes, [c ^ 128 for c in codes]] * 4)
        self.assertEqual(p["factor"].tolist(), [1.0] * 8)
        self.assertEqual(p["smooth"].tolist(), [1.0] * 256)
        self.assertNotIn("sf", p)
        self.check_export(p)

    def test_e2_midpoints_and_signs(self):
        ties = [0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
        x = ties + [-v for v in ties] + [6.0] * 16
        w = torch.tensor(x).repeat(8, 1)
        # Force unit global scale and a first group that reaches 6.
        w[:, 0] = 6.0
        w[1:, 16:] = 2688.0
        p = pack_weight(w, profile("nvfp4"))
        self.assertEqual(p["factor"].tolist(), [1.0] * 8)
        self.assertEqual(p["sf"][0].item(), 0x38)
        # Both signed zeros become code zero. -0.25 rounds to negative zero.
        self.assertEqual(
            p["codes"][0].tolist(),
            [7, 0x22, 0x44, 0x66, 0x80, 0xAA, 0xCC, 0xEE] + [0x77] * 8,
        )
        self.check_export(p)

    def test_scale_tiles_and_padding(self):
        # Six groups in each row, spanning two tiles in both axes.
        sf = torch.arange(136 * 6).reshape(136, 6).remainder(127)
        scales = torch.tensor([decode8(i) for i in range(127)])[sf]
        w = (scales * 12).repeat_interleave(16, dim=1)
        p = pack_weight(w, profile("nvfp4", weight_clip=0.5))
        expected = torch.zeros(2048, dtype=torch.uint8)
        for i in range(136):
            limit = scales[i].max() * 6
            for j in range(6):
                start = ((i // 128) * 2 + j // 4) * 512
                offset = (i % 32) * 16 + (i // 32 % 4) * 4 + j % 4
                expected[start + offset] = int(
                    (w[i, j * 16].clamp_max(limit) / 6)
                    .to(torch.float8_e4m3fn)
                    .view(torch.uint8)
                )
        self.assertTrue(torch.equal(expected, p["sf"]))

    def test_smoothing(self):
        w = torch.ones(8, 16, 1, 1, 2)
        w[3, 0, 0, 0, 1] = 16
        w[:, 1] = 0
        maxima = [4, 16, 0, 1e14, 1e-14, 2, 0.5] + [1] * 9
        spec = profile("fp8", smoothquant_alpha=0.5, input_max=maxima)
        p = pack_weight(w, spec)
        torch.testing.assert_close(
            p["smooth"][:7],
            torch.tensor([0.5, 1, 1, 4096, 1 / 4096, math.sqrt(2), math.sqrt(0.5)]),
        )
        spec["smoothquant_pow2"] = True
        spec["input_max"][6:9] = [0.49, 32, 1 / 32]
        p = pack_weight(w, spec)
        self.assertEqual(
            p["smooth"][:9].tolist(), [0.5, 1, 1, 4096, 1 / 4096, 2, 0.5, 8, 1 / 8]
        )

    def check_export(self, p):
        for name, t in p.items():
            self.assertEqual(t.device.type, "cpu")
            self.assertEqual(
                t.dtype, torch.uint8 if name in ("sf", "codes") else torch.float32
            )
            self.assertTrue(t.is_contiguous())
            self.assertFalse(t.requires_grad)


class Training(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(72)
        self.x = torch.randn(2, 32, 3, 3, 5, generator=gen, requires_grad=True)
        self.w = torch.randn(8, 32, 1, 1, 1, generator=gen, requires_grad=True)

    def test_fp8_storage_master_weights_tensor_peak_double_round(self):
        w = self.w.detach().repeat(1, 1, 1, 1, 3)
        x = self.x.detach().clone()
        x[-1, 0, 1, 1, 2] = 33.1  # Never sampled, still sets the scale.
        spec = profile(
            "fp8",
            activation_clip=0.9,
            weight_clip=0.8,
            smoothquant_alpha=1,
            input_max=[0.5, 2.0] * 16,
        )
        smooth = torch.tensor([0.5, 2.0] * 16).reshape(1, 32, 1, 1, 1)
        a = bf(x) / smooth
        b = w * smooth
        sx = a.abs().amax() * 0.9 / 448
        sw = b.abs().flatten(1).amax(1) * 0.8 / 448
        qa = (a / sx).clamp(-448, 448).to(torch.float8_e4m3fn).float()
        qb = (
            (b / sw[:, None, None, None, None])
            .clamp(-448, 448)
            .to(torch.float8_e4m3fn)
            .float()
        )
        product = F.conv3d(qa, qb, stride=2, padding=(0, 0, 1))
        scale = (sx * sw).view(1, -1, 1, 1, 1)
        bias = torch.arange(8).float() / 7
        expected = bf(bf(product) * scale + bias.view(1, -1, 1, 1, 1))
        actual = conv(x, w, bias, spec, stride=2, padding=(0, 0, 1))
        self.assertTrue(torch.equal(expected, actual))
        self.assertFalse(
            torch.equal(expected, bf(product * scale + bias.view(1, -1, 1, 1, 1)))
        )

    def test_nvfp4_rounding(self):
        def reference(v, limit):
            g = limit.amax() / 2688
            groups = v.clamp(-limit, limit).reshape(-1, 16)
            sf = (
                (groups.abs().amax(dim=1, keepdim=True) / (6 * g))
                .to(torch.float8_e4m3fn)
                .float()
            )
            t = groups / (sf * g)
            u = t.abs()
            code = (
                (u > 0.25).int()
                + (u >= 0.75)
                + (u > 1.25)
                + (u >= 1.75)
                + (u > 2.5)
                + (u >= 3.5)
                + (u > 5.0)
            )
            q = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])[code]
            return (q * t.sign() * sf).reshape_as(v), g

        spec = profile("nvfp4", weight_clip=0.7, activation_clip=0.8)
        x = bf(self.x.detach()).movedim(1, -1)
        w = self.w.detach().flatten(1)
        a, sx = reference(x, x.abs().amax() * 0.8)
        b, sw = reference(w, w.abs().amax(1, keepdim=True) * 0.7)
        product = F.conv3d(a.movedim(-1, 1), b.view_as(self.w))
        actual = conv(self.x, self.w, None, spec)
        self.assertTrue(torch.equal(actual, bf(bf(product) * (sx * sw))))

    def test_master_precision_and_ste(self):
        for fmt in ("fp32", "bf16", "fp8", "nvfp4"):
            out = conv(self.x, self.w, None, profile(fmt))
            self.assertEqual(out.dtype, torch.float32)
            if fmt == "bf16":
                self.assertTrue(torch.equal(out, bf(F.conv3d(bf(self.x), bf(self.w)))))
            if fmt == "fp32":
                self.assertTrue(torch.equal(out, F.conv3d(self.x, self.w)))
            for grad in torch.autograd.grad(out.square().mean(), (self.x, self.w)):
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.abs().sum(), 0)

    def test_ste_matches_frozen_dequantized_operands(self):
        # Even clipped entries propagate gradients. The peak and smoothing
        # factors are observers, with no derivative through calibration.
        spec = profile(
            "fp8",
            activation_clip=0.5,
            weight_clip=0.6,
            smoothquant_alpha=0.3,
            input_max=[1, 8] * 16,
        )
        y = conv(self.x, self.w, None, spec)
        dx, dw = torch.autograd.grad(y.sum(), (self.x, self.w))
        packed = pack_weight(self.w, spec)
        s = packed["smooth"].view(1, -1, 1, 1, 1)
        a = bf(self.x.detach()) / s
        sx = a.abs().amax() * 0.5 / 448
        qa = (a / sx).clamp(-448, 448).to(torch.float8_e4m3fn).float() * sx * s
        qb = (
            packed["codes"].view(torch.float8_e4m3fn).float()
            * packed["factor"][:, None]
        ).view_as(self.w) / s
        torch.testing.assert_close(dx, qb.sum(0, keepdim=True).expand_as(dx))
        torch.testing.assert_close(dw, qa.sum((0, 2, 3, 4), keepdim=True).expand_as(dw))

    def test_autocast_and_layout(self):
        for fmt in ("fp32", "bf16", "fp8", "nvfp4"):
            expected = conv(self.x, self.w, None, profile(fmt))
            with torch.autocast("cpu", torch.bfloat16):
                x = self.x.contiguous(memory_format=torch.channels_last_3d)
                actual = conv(x, self.w, None, profile(fmt))
            torch.testing.assert_close(actual, expected)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "needs a BF16-capable CUDA GPU",
    )
    def test_cuda_storage_and_backward(self):
        # Small integer products avoid summation-order sensitivity.
        for fmt in ("bf16", "fp8", "nvfp4"):
            x = self.x.detach().sign()
            w = self.w.detach().sign()
            expected = conv(x, w, None, profile(fmt))
            x = x.cuda().requires_grad_()
            w = w.cuda().requires_grad_()
            actual = conv(x, w, None, profile(fmt))
            self.assertTrue(torch.equal(actual.cpu(), expected))
            actual.sum().backward()
            self.assertTrue(
                torch.isfinite(x.grad).all() and torch.isfinite(w.grad).all()
            )

    def test_zero_has_usable_gradients(self):
        for fmt in ("fp8", "nvfp4"):
            for x0, w0 in ((0, 1), (1, 0)):
                x = torch.full_like(self.x, x0, requires_grad=True)
                w = torch.full_like(self.w, w0, requires_grad=True)
                y = conv(x, w, None, profile(fmt))
                self.assertEqual(y.abs().sum(), 0)
                y.sum().backward()
                self.assertTrue(
                    torch.isfinite(x.grad).all() and torch.isfinite(w.grad).all()
                )
                self.assertGreater(x.grad.abs().sum() + w.grad.abs().sum(), 0)
            tiny = torch.full_like(self.w, 1e-45)
            packed = pack_weight(tiny, profile(fmt))
            self.assertEqual(packed["codes"].sum(), 0)
            self.assertEqual(packed["factor"].sum(), 0)

    def test_invalid_inputs(self):
        for fmt in ("fp8", "nvfp4"):
            spec = profile(fmt)
            for bad in (math.inf, -math.inf, math.nan):
                with self.assertRaises(ValueError):
                    conv(self.x * bad, self.w, None, spec)
                with self.assertRaises(ValueError):
                    pack_weight(self.w * bad, spec)
            for kwargs in (
                {"activation_clip": 0},
                {"weight_clip": math.nan},
                {"activation_scale": "token"},
                {"smoothquant_alpha": 0.5},
                {"smoothquant_alpha": 0, "input_max": [-1] * 32},
                {"smoothquant_pow2": True},
            ):
                with self.assertRaises(ValueError):
                    conv(self.x, self.w, None, {**spec, **kwargs})
            for w in (self.w[1:], self.w[:, 1:]):
                with self.assertRaises(ValueError):
                    pack_weight(w, spec)
        with self.assertRaises(ValueError):
            conv(self.x, self.w, None, profile("nvfp4"), stride=2)
        with self.assertRaises(ValueError):
            pack_weight(self.w.repeat(1, 1, 1, 1, 3), profile("nvfp4"))

    def test_schedule(self):
        self.assertEqual(
            [schedule(i, 100) for i in (0, 70, 75, 80, 100)], [0, 0, 0.5, 1, 1]
        )
        self.assertEqual(schedule(1, 100, 0, 0), 1)
        self.assertEqual(schedule(100, 100, 1, 0), 0)
        for args in (
            (1, 0),
            (1, 100, 0.9, 0.2),
            (1, 100, -0.1, 0),
            (1, 100, math.nan, 0.1),
        ):
            with self.assertRaises(ValueError):
                schedule(*args)
