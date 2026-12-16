import json
import unittest

import numpy as np

if __package__:
    from . import quant_distill as qd
else:
    import quant_distill as qd


class OutputDistillation(unittest.TestCase):
    def setUp(self):
        self.base = {
            "model": "winding",
            "side": 8,
            "device": "cpu",
            "checkpoint_sha256": "test",
            "layers": {"head": {"weights": "fp8"}},
        }
        self.ref = np.zeros((2, 5, 8, 8, 8), dtype="f4")
        self.pred = self.ref.copy()
        self.pred[:, 0] += 0.005
        self.pred[:, 1] -= 0.001

    def test_signed_factors(self):
        adapter = qd.fit("winding", self.ref, self.pred, profile=self.base)
        self.assertEqual(
            adapter["layers_sha256"],
            "999424936ae3b1cfe5747203e1963fadee51b0eb86910e5994361f900f475b21",
        )
        self.assertNotIn("output_adapter", self.base)
        self.assertEqual(adapter["surface_input"], "scaled")
        self.assertEqual(adapter["windows"], 2)
        self.assertEqual(adapter["steps"], 16)
        self.assertFalse(adapter["fp32_qdq"])
        exact = qd.fit(
            "winding", self.ref, self.pred, profile=dict(self.base, fp32_qdq=True)
        )
        self.assertTrue(exact["fp32_qdq"])
        self.assertEqual(len(adapter["factors"]), 1)
        factor = adapter["factors"][0]
        self.assertTrue(all(abs(x) <= 127 for x in factor["u"] + factor["v"]))
        weight = np.outer(factor["u"], factor["v"]) * factor["scale"]
        x = qd._features(np.array([0.005]), np.array([-0.001]), np.array([3]), 8)
        correction = (x @ weight) * [0.02, 0.005]
        self.assertLess(np.max(np.abs([0.005, -0.001] + correction)), 0.0005)
        self.assertEqual(adapter, json.loads(json.dumps(adapter, allow_nan=False)))

    def test_same_maps_produce_zero_correction(self):
        out = qd.fit("winding", self.ref, self.ref, profile=self.base, rank=2)
        for factor in out["factors"]:
            self.assertFalse(any(factor["v"]))

    def test_wrong_input_rejected(self):
        for name, data, base in [
            ("qual", self.pred, self.base),
            ("winding", self.pred[1:], self.base),
            ("winding", self.pred, dict(self.base, output_adapter={})),
            ("winding", self.pred, dict(self.base, layers={})),
            ("winding", self.pred, dict(self.base, surface_input="other")),
            ("winding", self.pred, dict(self.base, side=32)),
        ]:
            with self.assertRaises(ValueError):
                qd.fit(name, self.ref, data, profile=base)
        self.pred[0, 0, 1, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            qd.fit("winding", self.ref, self.pred, profile=self.base)


if __name__ == "__main__":
    unittest.main()
