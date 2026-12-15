"""Optional offline CPU checks for the PyTorch provider with synthetic weights."""

import contextlib
import json
import runpy
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from winding_field import models

PROVIDER = Path(__file__).resolve().with_name("sprezzatura-ai")


class ProviderTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.stage = self.root / "predictions"
        self.stage.mkdir()
        self.weights = self.root / "synthetic.pt"
        self.enterContext(
            patch.object(models, "urlopen", side_effect=AssertionError("download"))
        )

    def invoke(self, name):
        args = [str(PROVIDER), name, "cpu", str(self.weights), str(self.stage)]
        with patch.object(sys, "argv", args):
            runpy.run_path(str(PROVIDER), run_name="__main__")

    def predict(self, name, pin, shape, outputs):
        ct = np.random.default_rng(19).integers(256, size=shape, dtype=np.uint8)
        np.save(self.stage / "ct.npy", ct, allow_pickle=False)
        # Only this test process trusts the synthetic fixture. Keep the actual
        # offline checkpoint lookup, digest check and strict state loading.
        with patch.object(models, pin, models.file_sha(self.weights)):
            self.invoke(name)
        self.assertEqual(
            {p.name for p in self.stage.iterdir()},
            {"ct.npy", *(k + ".npy" for k in outputs)},
        )
        np.testing.assert_array_equal(
            np.load(self.stage / "ct.npy", allow_pickle=False), ct
        )
        result = {}
        for key, axes in outputs.items():
            data = np.load(self.stage / (key + ".npy"), allow_pickle=False)
            self.assertEqual(data.shape, shape + axes)
            self.assertEqual(data.dtype, np.float32)
            self.assertTrue(np.isfinite(data).all())
            result[key] = data
        return result

    def test_offline_and_untrusted(self):
        for name in ("sd2", "qual-v2", "winding-surface"):
            with self.subTest(model=name):
                self.weights.unlink(missing_ok=True)
                with self.assertRaises(FileNotFoundError):
                    self.invoke(name)
                self.weights.write_bytes(b"invalid")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    self.invoke(name)
                self.assertEqual(list(self.stage.iterdir()), [])

    def test_winding_identity(self):
        # A metadata request must not try to load a checkpoint.
        args = [
            sys.executable,
            "-I",
            str(PROVIDER),
            "--winding-identity",
            "compile",
            "cpu",
        ]
        with contextlib.ExitStack() as stack:
            host, provider = socket.socketpair()
            stack.enter_context(host)
            stack.enter_context(provider)
            subprocess.run(args, stdin=provider, check=True, timeout=60)
            provider.close()
            with host.makefile("rb") as reply:
                size = int.from_bytes(reply.read(4), "little")
                self.assertTrue(0 < size <= 65536)
                data = json.loads(reply.read(size))
                self.assertEqual(reply.read(), b"")
            self.assertEqual(data["schema"], "sprezzatura-winding-identity-v1")
            self.assertRegex(data["implementation_sha256"], "^[0-9a-f]{64}$")
            self.assertEqual(data["devices"]["cpu"]["precision"], "fp32")
            self.assertEqual(data["devices"]["cpu"]["engine"], "eager")

    def test_sd2(self):
        from winding_field._vendor.vesuvius.neural_tracing.fiber_trace_3d.model import (
            build_fiber_trace_3d_model,
        )

        config = {
            "model_3d": {"features_per_stage": [4, 8, 16]},
            "patch_shape_zyx": [32] * 3,
        }
        net = build_fiber_trace_3d_model(config)
        with torch.no_grad():
            head = net.net.decoder.final_seg_layer
            head.weight.zero_()
            head.bias.copy_(torch.arange(7) - 4)
        torch.save({"config": config, "model": net.state_dict()}, self.weights)
        maps = self.predict("sd2", "MODEL_SHA", (9, 12, 15), {"presence": ()})
        np.testing.assert_allclose(
            maps["presence"], torch.sigmoid(torch.tensor(2.0)).item()
        )

    def test_sd2_session(self):
        from winding_field._vendor.vesuvius.neural_tracing.fiber_trace_3d.model import (
            build_fiber_trace_3d_model,
        )

        config = {
            "model_3d": {"features_per_stage": [4, 8, 16]},
            "patch_shape_zyx": [32] * 3,
        }
        net = build_fiber_trace_3d_model(config)
        with torch.no_grad():
            head = net.net.decoder.final_seg_layer
            head.weight.zero_()
            head.bias.fill_(1.0)
        torch.save({"config": config, "model": net.state_dict()}, self.weights)
        # Trust only this test fixture in the isolated child process.
        child_code = """
import sys, runpy
from winding_field import models
sys.argv.pop(0)
models.MODEL_SHA = sys.argv.pop()
runpy.run_path(sys.argv[0], run_name="__main__")
"""
        args = [
            sys.executable,
            "-I",
            "-c",
            child_code,
            str(PROVIDER),
            "sd2",
            "cpu",
            str(self.weights),
            str(self.stage),
            "--tiles",
            models.file_sha(self.weights),
        ]
        with contextlib.ExitStack() as stack:
            host, provider = socket.socketpair()
            stack.enter_context(host)
            stack.enter_context(provider)
            host.settimeout(60)
            with subprocess.Popen(args, stdin=provider) as process:
                provider.close()
                try:
                    for value in (2, 27):
                        ct = np.full((13, 14, 15), value, np.uint8)
                        np.save(self.stage / "ct.npy", ct, allow_pickle=False)
                        host.sendall(b"P")
                        self.assertEqual(host.recv(1), b"Y")
                        path = self.stage / "presence.npy"
                        result = np.load(path, allow_pickle=False)
                        self.assertEqual(result.shape, ct.shape)
                        np.testing.assert_allclose(
                            result, torch.sigmoid(torch.tensor(1.0)).item()
                        )
                        path.unlink()
                        # A second load would fail after the checkpoint is removed.
                        self.weights.unlink(missing_ok=True)
                    host.close()
                    self.assertEqual(process.wait(timeout=60), 0)
                finally:
                    if process.poll() is None:
                        process.kill()

    def test_qual(self):
        from winding_field._vendor import qual_model

        # Keep the 128-cubed CT and all seven stages, narrowing only the test model.
        plans = json.loads(
            Path(qual_model.__file__).with_name("qual_plans.json").read_bytes()
        )
        cfg = plans["configurations"]["3d_fullres"]["architecture"]["arch_kwargs"]
        cfg["features_per_stage"] = [2] * cfg["n_stages"]
        cfg["n_blocks_per_stage"] = [1] * cfg["n_stages"]
        detector = qual_model.FiberDetector
        net = detector(plans)
        logits = torch.tensor([0.0, 1.0, 2.0, 3.0])
        with torch.no_grad():
            head = net.backbone.decoder.seg_layers[-1]
            head.weight.zero_()
            head.bias.copy_(logits)
        extra = {
            k: v for k, v in net.state_dict().items() if not k.startswith("backbone.")
        }
        torch.save(
            {"network_weights": net.backbone.state_dict(), "auxiliary_weights": extra},
            self.weights,
        )
        with patch.object(qual_model, "FiberDetector", lambda _: detector(plans)):
            maps = self.predict(
                "qual-v2", "QUAL_MODEL_SHA", (128,) * 3, {"presence": (), "qual": (2,)}
            )
        probs = logits.softmax(0).numpy()
        np.testing.assert_allclose(maps["presence"], 1 - probs[0])
        for i in range(2):
            np.testing.assert_allclose(maps["qual"][..., i], probs[i + 1])

    def test_qual_stream(self):
        from winding_field._vendor import qual_model

        # Batches over the socket must match the pinned adapter window by window.
        plans = json.loads(
            Path(qual_model.__file__).with_name("qual_plans.json").read_bytes()
        )
        cfg = plans["configurations"]["3d_fullres"]["architecture"]["arch_kwargs"]
        cfg["features_per_stage"] = [2] * cfg["n_stages"]
        cfg["n_blocks_per_stage"] = [1] * cfg["n_stages"]
        detector = qual_model.FiberDetector
        net = detector(plans)
        extra = {
            k: v for k, v in net.state_dict().items() if not k.startswith("backbone.")
        }
        torch.save(
            {"network_weights": net.backbone.state_dict(), "auxiliary_weights": extra},
            self.weights,
        )
        digest = models.file_sha(self.weights)
        rng = np.random.default_rng(23)
        windows = rng.integers(256, size=(3, 128, 128, 128), dtype=np.uint8)
        # Give each window its own contrast so that the normalizer matters.
        windows[1] //= 4
        windows[2, :64] = 0
        with (
            patch.object(qual_model, "FiberDetector", lambda _: detector(plans)),
            patch.object(models, "QUAL_MODEL_SHA", digest),
        ):
            adapter = models.QualV2(path=self.weights, device="cpu", offline=True)
            expected = []
            for window in windows:
                fibres = torch.from_numpy(
                    adapter.predict(window)[2][16:112, 16:112, 16:112]
                ).permute(3, 0, 1, 2)
                pooled = torch.nn.functional.avg_pool3d(fibres, 2)
                expected.append(
                    ((fibres * 255).round().numpy(), (pooled * 255).round().numpy())
                )
        self.assertGreater(float(np.ptp(np.stack([e[1] for e in expected]))), 4.0)
        child_code = """
import sys, runpy
from winding_field import models
from winding_field._vendor import qual_model
sys.argv.pop(0)
models.QUAL_MODEL_SHA = sys.argv.pop()
detector = qual_model.FiberDetector
def narrow(plans):
    cfg = plans["configurations"]["3d_fullres"]["architecture"]["arch_kwargs"]
    cfg["features_per_stage"] = [2] * cfg["n_stages"]
    cfg["n_blocks_per_stage"] = [1] * cfg["n_stages"]
    return detector(plans)
qual_model.FiberDetector = narrow
runpy.run_path(sys.argv[0], run_name="__main__")
"""
        args = [
            sys.executable,
            "-I",
            "-c",
            child_code,
            str(PROVIDER),
            "qual-v2",
            "cpu",
            str(self.weights),
            str(self.stage),
            "--stream",
            "128",
            "16",
            "2",
            "fp32",
            "eager",
            "both",
            digest,
        ]

        def receive(host, count):
            data = bytearray()
            while len(data) < count:
                part = host.recv(count - len(data))
                self.assertTrue(part)
                data += part
            return bytes(data)

        with contextlib.ExitStack() as stack:
            host, provider = socket.socketpair()
            stack.enter_context(host)
            stack.enter_context(provider)
            host.settimeout(300)
            with subprocess.Popen(args, stdin=provider) as process:
                provider.close()
                try:
                    self.assertEqual(receive(host, 1), b"R")
                    # The weights stay loaded across batches of two and one.
                    self.weights.unlink()
                    for first, count in ((0, 2), (2, 1)):
                        host.sendall(b"B" + count.to_bytes(4, "little"))
                        host.sendall(windows[first : first + count].tobytes())
                        self.assertEqual(receive(host, 1), b"Y")
                        size = 2 * 96**3 + 2 * 48**3
                        raw = np.frombuffer(receive(host, count * size), np.uint8)
                        raw = raw.reshape(count, size)
                        for k in range(count):
                            full = raw[k, : 2 * 96**3].reshape(2, 96, 96, 96)
                            pooled = raw[k, 2 * 96**3 :].reshape(2, 48, 48, 48)
                            for got, want in zip((full, pooled), expected[first + k]):
                                error = np.abs(got.astype(np.float32) - want)
                                self.assertLessEqual(float(error.max()), 1.0)
                    host.close()
                    self.assertEqual(process.wait(timeout=60), 0)
                finally:
                    if process.poll() is None:
                        process.kill()
        # The worker leaves only its seconds per stage.
        files = list(self.stage.iterdir())
        self.assertTrue(files and all(f.name.startswith("timing-") for f in files))
        timing = json.loads(files[-1].read_text())
        self.assertEqual(set(timing), {"batches", "windows", "seconds"})
        self.assertEqual(
            set(timing["seconds"]),
            {"receive", "normalize", "network", "softmax", "measure", "reply"},
        )

    def test_eigen3(self):
        """The closed-form 3 by 3 eigen solver agrees with torch.linalg.eigh."""
        eigen3 = runpy.run_path(str(PROVIDER), run_name="provider")["_eigen3"]
        g = torch.Generator().manual_seed(3)
        a = torch.randn(500, 3, 3, generator=g, dtype=torch.float64)
        a = a @ a.transpose(-1, -2)
        a[:50] = torch.eye(3, dtype=torch.float64) * 2  # triple root
        a[50:100] = torch.diag(
            torch.tensor([1.0, 1.0, 4.0], dtype=torch.float64)
        )  # double root
        values, vectors = eigen3(a)
        expected = torch.linalg.eigh(a)[0]
        self.assertLess((values - expected).abs().max().item(), 1e-9)
        residual = a @ vectors - vectors * values.unsqueeze(-2)
        self.assertLess(residual.abs().max().item(), 1e-8)
        self.assertLess((vectors.norm(dim=-2) - 1).abs().max().item(), 1e-9)

    def test_ridge_nodes(self):
        # Crossed fibre layers: vertical fibres along Y, horizontal fibres along X.
        ridge_nodes = runpy.run_path(str(PROVIDER), run_name="provider")["ridge_nodes"]
        z, y, x = np.meshgrid(*(np.arange(96.0),) * 3, indexing="ij")

        def tubes(lateral, normal, first):
            lanes = np.abs((lateral - 8.0 + 6.0) % 12.0 - 6.0)
            layers = np.abs((normal - first + 8.0) % 16.0 - 8.0)
            return 0.9 * np.exp(-(lanes**2) / 8.0 - layers**2 / 5.12)

        window = np.stack([tubes(x, z, 0.0), tubes(y, z, 8.0)]).astype(np.float32)
        # Two vertical layers three samples apart: a contact that no node may mark.
        contact = (x > 60) & (np.abs(z - 49.5) < 6)
        near = 0.9 * np.exp(
            -(np.abs((x - 8.0 + 6.0) % 12.0 - 6.0) ** 2) / 8.0
            - np.minimum(np.abs(z - 48.0), np.abs(z - 51.0)) ** 2 / 5.12
        )
        window[0][contact] = near[contact]
        window[1][contact] = 0
        vertical, horizontal = (
            n.numpy() for n in ridge_nodes(torch.from_numpy(window), 16)
        )
        self.assertGreater(len(vertical), 1000)
        self.assertGreater(len(horizontal), 1000)
        for nodes, lateral in ((vertical, 0), (horizontal, 1)):
            self.assertEqual(nodes.shape[1], 10)
            # The edge of the contact zone is a step that no scan has. Leave it out.
            nodes = nodes[(nodes[:, 0] < 52) | (np.abs(nodes[:, 2] - 49.5) > 12)]
            position, direction, normal = nodes[:, :3], nodes[:, 3:6], nodes[:, 6:9]
            # Nodes lie in the core, on a lane and on a layer of their family.
            self.assertTrue(((position > 15) & (position < 80)).all())
            lane = np.abs((position[:, lateral] - 8.0 + 6.0) % 12.0 - 6.0)
            layer = np.abs((position[:, 2] - 8.0 * lateral + 8.0) % 16.0 - 8.0)
            self.assertLess(float(lane.max()), 0.2)
            self.assertLess(float(layer.max()), 0.2)
            self.assertGreater(float(np.abs(direction[:, 1 - lateral]).min()), 0.98)
            self.assertGreater(float(np.abs(normal[:, 2]).min()), 0.95)
        # The contact zone holds no vertical node.
        inside = (vertical[:, 0] > 64) & (np.abs(vertical[:, 2] - 49.5) < 4)
        self.assertFalse(inside.any())

    def test_winding(self):
        from winding_field._vendor.vesuvius.neural_tracing.winding_models.atlas_winding.model import (
            AtlasWindingModel,
        )

        net = AtlasWindingModel(
            embed_dim=4, pretrained=False, half_res_winding_heads=True
        )
        cfg = {"embed_dim": 4, "half_res_winding_heads": True}
        torch.save({"model": net.state_dict(), "cfg": cfg}, self.weights)
        del net
        maps = self.predict(
            "winding-surface",
            "WINDING_SURFACE_MODEL_SHA",
            (13, 14, 15),
            {"surface_prob": (), "phase": (), "normal_xyz": (3,)},
        )
        self.assertTrue(
            ((maps["surface_prob"] >= 0) & (maps["surface_prob"] <= 1)).all()
        )
        np.testing.assert_allclose(
            np.linalg.norm(maps["normal_xyz"], axis=-1), 1.0, atol=1e-6
        )
        self.assertGreater(np.ptp(maps["phase"]), 0.0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
