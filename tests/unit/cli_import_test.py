import unittest

from tools.qualification.verify_cli_import import assess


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

    def test_cpu_can_pass_without_claiming_other_checks(self):
        from tools.qualification.verify_cli_import import (
            CHECKS,
            CPU_CHECKS,
            CPU_OUTPUTS,
            HISTORICAL,
        )

        output = {name: "a" * 64 for name in CPU_OUTPUTS}
        steps = {name: {"status": "PASS"} for name in CPU_CHECKS}
        steps["golden"].update(
            identical=sorted(output), baseline=output, candidate=output.copy()
        )
        receipt = {
            "head": "new",
            "baseline": {"sha": "base"},
            "dirty": False,
            "core": {"matches_pin": True},
            "status": "PASS",
            "steps": steps,
        }
        result = assess(receipt, CPU_CHECKS, "new", "base")
        self.assertEqual(result["cpu"], "PASS")
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["historical_slim"], "NOT_RUN")
        self.assertEqual(result["cuda"], "NOT_RUN")
        self.assertEqual(result["full_comparison"], "INCONCLUSIVE")
        steps["e2e-native"] = {
            "status": "PASS",
            "method": "slim",
            "solver": "cuda-slim",
            "recipe": "cuda-resident-fp64-v1",
            "backend": "cuda-resident",
            "gpu": "fixture",
            "source_sha256": "d" * 64,
            "runtime_sha256": "c" * 64,
        }
        result = assess(receipt, CHECKS, "new", "base")
        self.assertEqual(result["cpu"], "PASS")
        self.assertEqual(result["cuda"], "PASS")
        self.assertEqual(result["candidate_comparison"], "PASS")
        self.assertEqual(result["full_comparison"], "INCONCLUSIVE")
        self.assertIn("historical native SLIM golden", result["outstanding"])

        control = {"native.pipeline.slim.charts": "b" * 64}
        steps[HISTORICAL] = {
            "status": "PASS",
            "identical": list(control),
            "baseline": control,
            "candidate": control.copy(),
        }
        required = (*CHECKS, HISTORICAL)
        self.assertEqual(
            assess(receipt, required, "new", "base")["full_comparison"], "PASS"
        )
        steps[HISTORICAL]["candidate"].clear()
        self.assertEqual(
            assess(receipt, required, "new", "base")["historical_slim"], "INCONCLUSIVE"
        )
        steps[HISTORICAL]["status"] = "FAIL"
        self.assertEqual(assess(receipt, required, "new", "base")["status"], "FAIL")
        steps[HISTORICAL]["status"] = "PASS"
        steps[HISTORICAL]["candidate"] = control.copy()
        steps["golden"]["candidate"]["field.solve.chunks"] = "b" * 64
        result = assess(receipt, required, "new", "base")
        self.assertEqual(result["cpu"], "INCONCLUSIVE")
        self.assertEqual(result["full_comparison"], "INCONCLUSIVE")
        self.assertEqual(result["historical_slim"], "PASS")
        steps["golden"]["status"] = "FAIL"
        steps["e2e-native"]["solver"] = "flatboi-slim"
        result = assess(receipt, required, "new", "base")
        self.assertEqual(result["cpu"], "FAIL")
        self.assertEqual(result["cuda"], "INCONCLUSIVE")
        self.assertEqual(result["full_comparison"], "FAIL")
