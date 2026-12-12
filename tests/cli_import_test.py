import unittest

from tools.verify_cli_import import assess


class CliAssessment(unittest.TestCase):
    def test_skipped_backend_and_missing_outputs(self):
        receipt = {
            "head": "new",
            "baseline": {"sha": "base"},
            "dirty": False,
            "core": {"matches_pin": True},
            "status": "PASS",
            "steps": {
                "golden": {
                    "status": "PASS",
                    "identical": ["native.pipeline.default.charts"],
                },
                "e2e-native": {"status": "WARN", "solver": "libigl-lscm"},
            },
        }
        result = assess(receipt, ["golden", "e2e-native"], "new", "base")
        self.assertEqual(result["status"], "INCONCLUSIVE")
        self.assertIn("historical native SLIM golden", result["outstanding"])
        self.assertIn("resident GPU SLIM execution", result["outstanding"])
        with self.assertRaises(ValueError):
            assess(receipt, ["golden", "e2e-native", "flags"], "new", "base")
        with self.assertRaises(ValueError):
            assess(receipt, ["golden", "e2e-native"], "other", "base")
