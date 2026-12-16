"""Cross-check quantized operands with the production host decoder, before GEMM."""

import itertools
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch
from fiber9q.quant import _bf16, _operands, pack_weight


class NativePacking(unittest.TestCase):
    def test_native_operands(self):
        engine = Path(__file__).resolve().parents[3] / "engine"
        nn = engine / "src/nn"
        compiler = shutil.which("c++")
        if not compiler or not (nn / "fiber9_packed.hpp").exists():
            self.skipTest("needs a C++20 compiler and the native engine source")
        with tempfile.TemporaryDirectory() as tmp:
            oracle = Path(tmp) / "quant_oracle"
            subprocess.run(
                [
                    compiler,
                    "-std=c++20",
                    f"-I{nn}",
                    f"-I{engine / 'include'}",
                    Path(__file__).with_name("quant_oracle.cpp"),
                    "-o",
                    oracle,
                ],
                check=True,
            )
            payload, expected = fixtures()
            result = subprocess.run(
                [oracle], input=payload, stdout=subprocess.PIPE, check=True
            )
            actual = torch.frombuffer(bytearray(result.stdout), dtype=torch.float32)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def fixtures():
    # Include groups crossing both dimensions of the 128 x 4 CUDA scale tile.
    gen = torch.Generator().manual_seed(812)
    payload = bytearray()
    expected = []
    for fmt, (m, k), wc, ac, alpha, pow2 in itertools.product(
        ("nvfp4", "fp8"),
        ((136, 96), (8, 32), (64, 128)),
        (1.0, 0.81),
        (0.3, 0.95, 1.0),
        (None, 0.5, 1.0),
        (True, False),
    ):
        if alpha is None and pow2:
            continue
        spec = {
            "weights": fmt,
            "activations": fmt,
            "weight_clip": wc,
            "activation_clip": ac,
            "smoothquant_alpha": alpha,
            "smoothquant_pow2": pow2,
            "input_max": torch.rand(k, generator=gen).tolist(),
        }
        x = torch.randn(1, k, 3, 2, 5, generator=gen)
        w = torch.randn(m, k, 1, 1, 1, generator=gen)
        x[0, :16, 0, 0, 0] = 0
        w[:2] = 0
        w[-1, :8] *= 200
        x[0, 16, 2, 1, 4] *= 200
        x[0, 3] *= 1e-8
        packed = pack_weight(w, spec)
        payload.extend(struct.pack("=IIIIf", m, k, 30, fmt == "nvfp4", ac))
        payload.extend(x.numpy().tobytes())
        for name in ("codes", "factor", "smooth", "sf"):
            if name in packed:
                payload.extend(packed[name].numpy().tobytes())
        a, b, restore = _operands(_bf16(x), w, spec, fmt, wc, ac)
        # STE uses unit scale on zero rows so that they can learn. Restore
        # the true zero here when comparing to the serialized multiplier.
        factor = torch.where(packed["factor"] == 0, 0.0, restore.flatten())
        expected.extend((a.flatten(), b.flatten(), factor))
    return bytes(payload), torch.cat(expected)
