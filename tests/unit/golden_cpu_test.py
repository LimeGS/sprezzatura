"""Regression cases for cross-run CPU drift, including shared probe changes."""

import json
import os
import subprocess
import tempfile
import unittest
from copy import deepcopy
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from tools.qualification import golden_cpu as golden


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

    def test_portability_preserves_reference_identity_and_cannot_claim_replay(self):
        source = self.record["source"] | {"python": "3.12.16"}
        with patch.object(golden.platform, "machine", return_value="arm64"):
            self.assertEqual(
                golden.recorded_products(source, portable=True), self.expected
            )
            with self.assertRaisesRegex(ValueError, "Linux x86_64"):
                golden.recorded_products(source)
            with self.assertRaisesRegex(ValueError, "campaign"):
                golden.recorded_products(source | {"campaign": "new"}, portable=True)
        with self.assertRaisesRegex(ValueError, "cannot certify"):
            golden.verify(Path("."), portable=True, recorded=True)

    def test_replay_checks_all_processors_before_requesting_skylakex(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = Path(tmp) / "cpuinfo"
            self.assertIsNone(golden.replay_profile(info)["openblas_coretype"])
            complete = "model name : A\nflags : avx avx2 fma avx512f avx512cd avx512bw avx512dq avx512vl"
            info.write_text(complete)
            profile = golden.replay_profile(info)
            self.assertEqual(profile["openblas_coretype"], "SkylakeX")
            self.assertEqual(profile["missing_skylakex_flags"], [])
            for other in ("", "flags : avx avx2 fma", "flags : avx512f"):
                info.write_text(complete + "\n\nmodel name : B\n" + other)
                profile = golden.replay_profile(info)
                self.assertIsNone(profile["openblas_coretype"])
                self.assertIn("avx512vl", profile["missing_skylakex_flags"])
                self.assertEqual(profile["cpu_models"], ["A", "B"])

    def test_isolated_probe_receives_only_the_selected_profile(self):
        script = b"""
import json, os, sys
print("Core: simulated", file=sys.stderr)
print("other diagnostic", file=sys.stderr)
print(json.dumps([os.getenv("OPENBLAS_CORETYPE"), os.getenv("OPENBLAS_VERBOSE")]))
"""
        with (
            patch.dict(os.environ, OPENBLAS_CORETYPE="user override"),
            patch.object(golden, "export_tree", return_value=Path("unused")),
            patch.object(golden, "declared_dependencies", return_value={}),
            patch.object(golden.sys, "stderr", new_callable=StringIO) as errors,
        ):
            for profile, expected in (
                (None, [None, None]),
                ({"openblas_coretype": None}, [None, "2"]),
                ({"openblas_coretype": "SkylakeX"}, ["SkylakeX", "2"]),
            ):
                products, cost, _ = golden.probe(
                    {"cli": "a", "core": "b"}, script, reference=None, profile=profile
                )
                self.assertEqual(products, expected)
                self.assertEqual(cost["openblas_cores"], ["simulated"])
            self.assertIn("other diagnostic", errors.getvalue())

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

    def test_linux_ci_requires_one_exact_reference_and_matching_dispatch(self):
        self.assertEqual(
            set(golden.HASWELL_UV),
            {
                "legacy.parameterize",
                "matrix.lscm.patches",
                "native_sheet.mean_value_map",
            },
        )
        haswell = {
            side: values | golden.HASWELL_UV for side, values in self.products.items()
        }
        measurements = {
            side: {"openblas_cores": ["Haswell", "Haswell"]} for side in haswell
        }

        def check(results, forced=None, failures=None):
            return golden.ci_comparison(
                results,
                failures or {},
                self.expected,
                {"openblas_coretype": forced},
                measurements,
            )

        verdict = check(haswell)
        self.assertEqual(verdict["status"], "PASS")
        self.assertEqual(verdict["scope"], "ci-haswell-cpu")
        self.assertIsNone(verdict["recorded_receipt_sha256"])
        self.assertEqual(len(verdict["reference_products"]), 9)
        self.assertEqual(check(self.products, "SkylakeX")["status"], "FAIL")
        skx = {side: {"openblas_cores": ["SkylakeX"]} for side in measurements}
        with patch.dict(measurements, skx):
            self.assertEqual(check(self.products, "SkylakeX")["status"], "PASS")
            self.assertEqual(check(haswell, "SkylakeX")["status"], "FAIL")
            for measurement in measurements.values():
                with patch.dict(measurement, openblas_cores=[]):
                    self.assertEqual(check(self.products, "SkylakeX")["status"], "FAIL")
        self.assertEqual(check(self.products)["status"], "FAIL")
        self.assertEqual(
            check(haswell, failures={"current": ["denied"]})["status"], "FAIL"
        )
        for key in golden.CPU_OUTPUTS:
            drift = {side: values | {key: "0" * 64} for side, values in haswell.items()}
            self.assertEqual(check(drift)["status"], "FAIL")
        for measurement in measurements.values():
            for cores in ([], ["SkylakeX"], ["Haswell", "SkylakeX"]):
                with patch.dict(measurement, openblas_cores=cores):
                    self.assertEqual(check(haswell)["status"], "FAIL")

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
