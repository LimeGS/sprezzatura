"""Failure handling for the host operation evidence. No science venv needed."""

import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch

from tools.operation_science import EXTERNAL, Replay, main


class OperationScienceTests(unittest.TestCase):
    def test_no_profile_passes_unexecuted_cases(self):
        for profile in ("cpu", "all"):
            suite = Replay()
            result = suite.report(profile, {})
            self.assertEqual(result["counts"]["NOT_RUN"], 59)
            self.assertFalse(result["profile_checks_passed"])
            self.assertFalse(result["qualified"])

    def test_cpu_keeps_external_requirements_visible(self):
        suite = Replay()
        for name, row in suite.rows.items():
            if name not in EXTERNAL:
                row.update(status="PASS")
        blockers = {name: "fixture intentionally unavailable" for name in EXTERNAL}
        cpu = suite.report("cpu", blockers)
        self.assertEqual(
            cpu["counts"], {"PASS": 55, "BLOCKED": 4, "FAIL": 0, "NOT_RUN": 0}
        )
        self.assertTrue(cpu["profile_checks_passed"])
        self.assertFalse(cpu["qualified"])
        self.assertFalse(suite.report("all", blockers)["profile_checks_passed"])
        suite.rows["run"].update(status="NOT_RUN")
        blockers["run"] = "missing input"
        self.assertFalse(suite.report("cpu", blockers)["profile_checks_passed"])
        suite.rows["run"].update(status="PASS")
        suite.rows["models"].update(status="FAIL")
        self.assertFalse(suite.report("cpu", blockers)["profile_checks_passed"])

    def test_success_exit_without_correct_products_fails(self):
        suite = Replay()
        cli = ModuleType("winding_field.cli")
        cli.main = lambda argv: 0
        with patch.dict(sys.modules, {"winding_field.cli": cli}):
            with self.assertRaises(AssertionError), suite.run("run"):
                raise AssertionError("bad receipt")
            self.assertEqual(suite.rows["run"]["status"], "FAIL")
            with self.assertRaisesRegex(ValueError, "duplicate"), suite.run("run"):
                self.fail("a route can only run once")
            cli.main = lambda argv: 75
            with (
                redirect_stderr(io.StringIO()),
                self.assertRaises(RuntimeError),
                suite.run("status"),
            ):
                self.fail("nonzero launch reached verification")
            self.assertEqual(suite.rows["status"]["exit_code"], 75)
            self.assertEqual(suite.rows["status"]["status"], "FAIL")

    def test_setup_error_still_writes_one_report_and_refuses_overwrite(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            with (
                patch.object(sys, "argv", ["probe", "--output", str(path)]),
                patch("tools.operation_science.installed", side_effect=RuntimeError),
                redirect_stderr(io.StringIO()),
                redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(main(), 1)
                report = json.loads(path.read_text())
                self.assertEqual(
                    report["errors"], [{"group": "setup", "error": "RuntimeError"}]
                )
                self.assertEqual(len(report["operations"]), 59)
                with self.assertRaises(FileExistsError):
                    main()
