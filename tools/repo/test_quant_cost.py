"""Exercise cost-ranked quantization with deterministic synthetic timings."""

import json
import math
import unittest

from quant_search import expand, optimize

CONV = (32, 32, 3, 3, 3)
DECODER = "decoder.block_192.first"
PROJECTION = "backbone.blocks.1.attn.proj"
MLP = "backbone.blocks.9.mlp.fc2"


def layer(cost_ms, rows=128, shape=(32, 32)):
    params = math.prod(shape)
    return {
        "input_max": [0.5] * shape[1],
        "shape": list(shape),
        "params": params,
        "macs": params * rows,
        "cost_ms": cost_ms,
    }


def success(layers):
    return {"passed": True, "penalty": 0.0}


def search(layers, evaluate=success, *, model="winding", formats="fp8", budget=8, **kw):
    return optimize(
        {"model": model, "layers": layers},
        evaluate,
        objective="speed-quality",
        reference_ms=100.0,
        formats=formats,
        budget=budget,
        **kw,
    )


class CostTests(unittest.TestCase):
    def test_qual_first_prefix_uses_time_and_whole_forward(self):
        names = [f"encoder.stages.{i}.blocks.0.conv1.conv" for i in range(3)]
        layers = {
            names[0]: layer(7, 8192, CONV),
            names[1]: layer(15, 256, CONV),
            names[2]: layer(27, 128, CONV),
        }
        best, history = search(layers, model="qual", budget=1)
        self.assertEqual(len(history), 1)
        self.assertEqual(set(best), set(names[1:]))
        self.assertAlmostEqual(history[0]["cost"]["modeled_speedup"], 100 / 79)

    def test_winding_hidden_convolution_and_projection_exclude_head(self):
        layers = {
            DECODER: layer(18, shape=CONV),
            PROJECTION: layer(10),
            "heads.Q.0": layer(66, shape=CONV),
        }
        _, history = search(layers)
        self.assertEqual(set(history[0]["layers"]), {DECODER, PROJECTION})
        for row in history:
            self.assertNotIn("heads.Q.0", row["layers"])

    def test_nvfp4_needs_aligned_pointwise_layers(self):
        layers = {
            DECODER: layer(40, shape=CONV),
            PROJECTION: layer(25, shape=(32, 16)),
            MLP: layer(20),
        }
        best, history = search(layers, formats="nvfp4")
        self.assertEqual(set(best), {MLP})
        for row in history:
            self.assertEqual(set(row["layers"]), {MLP})
            cfg = row["layers"][MLP]
            self.assertEqual((cfg["weights"], cfg["activations"]), ("nvfp4", "nvfp4"))
            self.assertAlmostEqual(row["cost"]["modeled_speedup"], 100 / 85)

    def test_unprofitable_or_unsupported_layers_do_not_consume_budget(self):
        layers = {
            MLP: layer(20, 64),
            PROJECTION: layer(20, shape=(32, 24)),
            "backbone.blocks.1.attn.qkv": layer(20, shape=(33, 32)),
        }
        self.assertEqual(
            search(layers, lambda _: self.fail("unexpected trial")), ({}, [])
        )

    def test_padded_tiles_and_overlapping_layer_times(self):
        # The final tile still takes a full product after the first 8192 rows.
        for rows, padded in [(69, 128), (12_000, 16_384)]:
            with self.subTest(rows=rows):
                _, history = search({MLP: layer(120, rows)}, budget=1)
                self.assertAlmostEqual(
                    history[0]["cost"]["modeled_speedup"], 2 * rows / padded
                )

    def test_geometry_rejection_and_unique_trials(self):
        layers = {DECODER: layer(45, shape=CONV), PROJECTION: layer(25), MLP: layer(20)}
        calls = []

        def reject(candidate):
            calls.append(candidate)
            return {"passed": False, "penalty": 2.0}

        best, history = search(layers, reject, budget=5)
        self.assertFalse(best)
        self.assertEqual(len(calls), 5)
        self.assertEqual(
            len({json.dumps(c, sort_keys=True) for c in calls}), len(calls)
        )
        self.assertEqual(
            calls, [expand({"layers": layers}, h["layers"]) for h in history]
        )

    def test_measured_speed_overrides_projection(self):
        layers = {DECODER: layer(50, shape=CONV), MLP: layer(35)}

        def measured(candidate):
            return dict(
                success(candidate),
                latency_ms=80 if set(candidate) == {DECODER} else 110,
            )

        best, history = search(layers, measured, baseline_ms=100)
        self.assertTrue(any(len(h["layers"]) == 2 for h in history))
        self.assertEqual(set(best), {DECODER})
        for latency in (100, 110):

            def slow(candidate, latency=latency):
                return dict(success(candidate), latency_ms=latency)

            best, _ = search(layers, slow, baseline_ms=100)
            self.assertEqual(best, {})

    def test_sensitivity_singleton_must_be_rechecked(self):
        layers = {MLP: layer(8), DECODER: layer(50, shape=CONV)}
        probe = {
            "layers": {MLP: {"weights": "fp8", "activations": "fp8"}},
            "result": success({}),
        }
        best, history = search(
            layers,
            lambda _: {"passed": False, "penalty": 2.0},
            sensitivity_history=[probe],
            budget=1,
        )
        self.assertEqual(best, {})
        self.assertEqual(history[0]["layers"], probe["layers"])
        self.assertFalse(history[0]["result"]["passed"])

    def test_invalid_timing_and_retry_cost(self):
        with self.assertRaisesRegex(ValueError, "timing"):
            search({MLP: layer(float("nan"))})
        best, trials = search(
            {MLP: layer(20)}, lambda _: dict(success({}), retry_fraction=0.25)
        )
        self.assertFalse(best)
        self.assertLess(trials[0]["cost"]["modeled_speedup"], 1)
