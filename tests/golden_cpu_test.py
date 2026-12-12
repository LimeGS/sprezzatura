"""Regression cases for cross-run CPU drift, including shared probe changes."""

import json
import os
import subprocess
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from tools import golden_cpu as golden


class GoldenCPU(unittest.TestCase):
    def setUp(self):
        self.record = json.loads(golden.RECORDED.read_bytes())["golden"]
        self.expected = self.record["baseline"]
        self.products = {
            side: self.record[side].copy()
            for side in ("baseline", "current", "candidate")
        }

    def test_reviewed_receipt_and_reference_identity(self):
        source = self.record["source"].copy()
        with (
            patch.object(golden.sys, "platform", "linux"),
            patch.object(golden.platform, "machine", return_value="x86_64"),
        ):
            self.assertEqual(golden.recorded_products(source), self.expected)
            for name in (
                "campaign",
                "baseline",
                "current",
                "verifier_sha256",
                "current_commits",
            ):
                with self.subTest(field=name), self.assertRaisesRegex(ValueError, name):
                    golden.recorded_products({**source, name: "different"})
        with (
            patch.object(golden, "RECORDED_SHA256", "0" * 64),
            self.assertRaisesRegex(ValueError, "digest"),
        ):
            golden.recorded_products(source)

    def test_measured_probe_separates_products_and_propagates_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            script = work / "probe.py"
            script.write_text("""print("diagnostic")\nprint('{"key":"digest"}')\n""")
            products, cost = golden.measured_probe(script, work, os.environ.copy())
            self.assertEqual(products, {"key": "digest"})
            self.assertGreater(cost["peak_rss_bytes"], 0)
            self.assertGreater(cost["wall_s"], 0)
            script.write_text('print("{}")\nraise SystemExit(7)\n')
            with self.assertRaises(subprocess.CalledProcessError) as error:
                golden.measured_probe(script, work, os.environ.copy())
            self.assertEqual(error.exception.returncode, 7)

    def test_common_drift_is_detected_even_when_all_three_match(self):
        self.assertEqual(
            golden.compare(self.products, {}, self.expected)["status"], "PASS"
        )
        for product in golden.CPU_OUTPUTS:
            changed = deepcopy(self.products)
            for values in changed.values():
                values[product] = "0" * 64
            verdict = golden.compare(changed, {}, self.expected)
            self.assertEqual(verdict["status"], "FAIL")
            self.assertEqual(
                verdict["recorded_differences"], {side: [product] for side in changed}
            )

    def test_incomplete_or_denied_measurements_fail(self):
        for side in self.products:
            changed = deepcopy(self.products)
            changed[side].pop("field.solve.chunks")
            for expected in (self.expected, None):
                self.assertEqual(
                    golden.compare(changed, {}, expected)["status"], "FAIL"
                )
                self.assertEqual(
                    golden.compare(self.products, {side: ["denied"]}, expected)[
                        "status"
                    ],
                    "FAIL",
                )
