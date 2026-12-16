"""Run with python -m unittest discover -s tools/repo -p test_quant_search.py."""

import json
import unittest

from quant_search import expand, optimize, sensitivity, smoothing_control


def calibration(model="winding"):
    if model == "winding":
        names = [
            f"backbone.blocks.{i}.{op}"
            for i in range(10)
            for op in ("attn.qkv", "mlp.fc1", "mlp.fc2")
        ]
    else:
        names = [f"encoder.stages.{i}.blocks.0.conv1.conv" for i in range(7)]
    return {
        "model": model,
        "layers": {
            n: {
                "input_max": [0.5] * 16,
                "shape": [16, 16],
                "params": 256,
                "macs": 256 * (1 + i),
            }
            for i, n in enumerate(names)
        },
    }


def success(layers):
    return {"passed": True, "penalty": 0.0}


def reject(layers):
    return {"passed": False, "penalty": 2.0}


class SearchTests(unittest.TestCase):
    def test_warm_starts_and_replay(self):
        c = calibration()
        observed = []

        def run(layers):
            observed.append(layers)
            return success(layers)

        _, history = optimize(c, run, budget=3)
        self.assertEqual(len(history), 3)
        self.assertEqual(
            set(observed[0]), {"backbone.blocks.8.mlp.fc2", "backbone.blocks.9.mlp.fc2"}
        )
        self.assertEqual(len(observed[1]), 20)
        for cfg in observed[2].values():
            self.assertEqual(cfg["smoothquant_alpha"], 0.5)
            self.assertEqual(cfg["input_max"], [0.5] * 16)
        self.assertNotIn("input_max", json.dumps(history))
        self.assertEqual([expand(c, h["layers"]) for h in history], observed)

    def test_budget_and_rejected_fallback(self):
        c = calibration("qual")
        best, h = optimize(c, reject, budget=4)
        self.assertEqual(best, {})
        self.assertEqual([len(row["layers"]) for row in h], [3, 1, 3, 4])
        self.assertEqual(optimize(c, success, budget=0), ({}, []))
        self.assertEqual(optimize(c, success, objective="reference"), ({}, []))

    def test_compounding_error(self):
        c = calibration("qual")

        def run(layers):
            return {"passed": len(layers) <= 2, "penalty": len(layers) / 2}

        probes = sensitivity(c, success, formats="fp8")
        best, h = optimize(c, run, budget=24, sensitivity_history=probes, formats="fp8")
        self.assertEqual(len(best), 2)
        self.assertTrue(
            any(row["phase"] == "joint" and not row["result"]["passed"] for row in h)
        )
        self.assertEqual(
            len(h), len({json.dumps(x["layers"], sort_keys=True) for x in h})
        )
        self.assertTrue(
            any(expand(c, x["layers"]) == best and x["result"]["passed"] for x in h)
        )
        self.assertEqual(optimize(c, reject, sensitivity_history=probes)[0], {})

    def test_formats_and_sweep(self):
        c = calibration()
        rows = sensitivity(c, success)
        self.assertEqual(len(rows), 30 * 5)
        self.assertTrue(all(len(row["layers"]) == 1 for row in rows))
        self.assertEqual(len(sensitivity(c, success, budget=1)), 1)
        self.assertEqual(len(sensitivity(c, success, budget=0)), 0)
        self.assertEqual(len(sensitivity(c, success, formats="bf16,fp8")), 60)
        for info in c["layers"].values():
            info.update(shape=[16, 12], input_max=[0] * 12)
        self.assertEqual(sensitivity(c, success, formats="nvfp4"), [])

    def test_clip_and_alpha(self):
        c = calibration("qual")
        rows = sensitivity(
            c, success, formats="fp8", alphas=(0, 0.5, 1), clips=(1, 0.95)
        )
        self.assertTrue(any("weight_clip" in json.dumps(x) for x in rows))
        self.assertTrue(any("activation_clip" in json.dumps(x) for x in rows))
        self.assertTrue(any("smoothquant_alpha" in json.dumps(x) for x in rows))

    def test_native_pairs_and_distribution(self):
        c = calibration()
        # Magnitudes around 1 with one 32-valued outlier.
        hist = [0] * (132 * 16 + 1)
        hist[127 * 16] = 9999
        hist[132 * 16] = 1
        for layer in c["layers"].values():
            layer.update(input_histogram=hist, input_max=[32.0] * 16)
        probes = sensitivity(c, success, native_only=True)
        self.assertEqual(len(probes), 60)
        _, rows = optimize(c, success, native_only=True, budget=50)
        self.assertTrue(any(row["phase"] == "p999" for row in rows))
        for row in rows:
            for cfg in row["layers"].values():
                self.assertEqual(cfg["weights"], cfg["activations"])
                self.assertNotIn("activation_scale", cfg)
                if row["phase"] == "p999":
                    self.assertAlmostEqual(cfg["activation_clip"], 1.0625 / 32)
        hist[0] = -1
        with self.assertRaises(ValueError):
            optimize(c, success, budget=20)

    def test_sparse_single_group(self):
        c = calibration()
        layer = next(iter(c["layers"].values()))
        hist = [0] * (127 * 16 + 1)
        hist[0], hist[-1] = 99999, 1
        layer.update(input_histogram=hist, input_max=[1.0] * 16)
        c["layers"] = {"backbone.blocks.2.attn.qkv": layer}
        _, rows = optimize(c, success, budget=12)
        self.assertTrue(rows)
        self.assertFalse(any(row["phase"].startswith("p99") for row in rows))

    def test_winding_fc2_and_phase_protection(self):
        c = calibration()
        names = ["backbone.blocks.9.mlp.fc2", "backbone.blocks.8.mlp.fc2"]
        c["layers"]["head.phase"] = dict(c["layers"][names[0]], macs=10**12)
        probes = sensitivity(c, success)
        self.assertEqual([next(iter(r["layers"])) for r in probes[:2]], names)
        _, rows = optimize(c, success, budget=80, sensitivity_history=probes)
        self.assertEqual([list(r["layers"]) for r in rows[3:5]], [[n] for n in names])
        for row in probes + rows:
            self.assertNotIn("head.phase", row["layers"])

    def test_protected_channels_and_accounting(self):
        for model in ("qual", "winding"):
            c = calibration(model)
            for layer in c["layers"].values():
                layer["input_max"][0] = 20
                layer["weight_max"] = [0.01, 3] + [1] * 14
            _, rows = optimize(c, success, formats="fp8", budget=12)
            row = next(r for r in rows if r["phase"] == "protected")
            for cfg in row["layers"].values():
                self.assertEqual(cfg["protected_channels"], [1])
                self.assertEqual(cfg["smoothquant_alpha"], 0.5)
            cost = row["cost"]
            self.assertEqual(cost["protected_params"], cost["selected_params"] // 16)
            self.assertAlmostEqual(
                cost["weight_saving_fraction"],
                0.5 * 15 / 16 * len(row["layers"]) / len(c["layers"]),
            )
            _, packed = optimize(
                c, success, native_only=True, budget=20, sensitivity_history=[row]
            )
            self.assertNotIn("protected_channels", json.dumps(packed))
            layer["weight_max"] = [0.1]
            with self.assertRaisesRegex(ValueError, "weight maxima"):
                optimize(c, success)

    def test_smoothing_control_and_pow2(self):
        c = calibration()
        _, rows = optimize(c, success, budget=12)
        row = next(r for r in rows if r["phase"] == "pow2")
        expanded = expand(c, row["layers"])
        first = next(iter(expanded))
        expanded[first]["protected_channels"] = [0]
        control = smoothing_control(expanded)
        self.assertEqual(control[first]["protected_channels"], [0])
        self.assertEqual(set(control), set(expanded))
        for name, item in control.items():
            self.assertTrue(item["smoothquant_pow2"])
            self.assertEqual(item["input_max"], c["layers"][name]["input_max"])
            self.assertEqual(item["weights"], "bf16")
            self.assertEqual(item["activations"], "bf16")
            self.assertEqual(expanded[name]["weights"], "fp8")
        self.assertEqual(smoothing_control(rows[0]["layers"]), {})
        _, rows = optimize(c, success, alphas=(), budget=12)
        self.assertNotIn("smoothquant", json.dumps(rows))

    def test_latency(self):
        c = calibration()

        def measured(layers):
            return {**success(layers), "latency_ms": 1.0 if len(layers) == 2 else 3.0}

        best, _ = optimize(
            c, measured, objective="throughput", budget=2, baseline_ms=2.0
        )
        self.assertEqual(len(best), 2)
        best, _ = optimize(
            c, measured, objective="throughput", budget=2, baseline_ms=0.5
        )
        self.assertEqual(best, {})

    def test_invalid_inputs(self):
        c = calibration()
        for option in (
            {"budget": -1},
            {"clips": [0]},
            {"alphas": [1.2]},
            {"formats": "unknown"},
        ):
            with self.assertRaises(ValueError):
                optimize(c, success, **option)
        with self.assertRaises(ValueError):
            optimize(c, lambda p: {"passed": True, "penalty": float("nan")})
        next(iter(c["layers"].values()))["input_max"][0] = float("inf")
        with self.assertRaises(ValueError):
            sensitivity(c, success)


if __name__ == "__main__":
    unittest.main()
