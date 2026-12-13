import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import qualification as q


class Qualification(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "new"

    def test_plans_are_ordered_and_unique(self):
        for action in q.ACTIONS:
            with self.subTest(action=action):
                names = set()
                jobs = q.plan(action, self.out)
                self.assertTrue(jobs)
                for job in jobs:
                    self.assertTrue(set(job.requires) <= names)
                    self.assertNotIn(job.name, names)
                    self.assertNotIn("--historical-slim", job.argv)
                    names.add(job.name)
                self.assertEqual(len({(j.cwd, j.argv) for j in jobs}), len(jobs))
        local = {j.name for j in q.plan("verify", self.out)}
        release = {j.name for j in q.plan("qualify", self.out)}
        self.assertTrue(
            {
                "packages",
                "native",
                "precision",
                "cli-reference",
                "ct-reference",
                "tiles",
                "amg",
                "sdk-cli",
                "installed-identity",
                "profiles",
                "core-cpu",
                "cli-cpu",
                "bridges",
                "lean-wheel",
                "lean-sdist",
            }
            <= local
        )
        self.assertTrue(local < release)
        self.assertTrue(
            {
                "matrix",
                "studio",
                "browser",
                "cuda-slim",
                "cuda-eager",
                "cuda-fused",
                "multigpu",
            }
            <= release - local
        )
        self.assertNotIn("core-resume", local)
        self.assertNotIn("cli-resume", local)

    def test_ct_sampler_requires_native_and_installed_science(self):
        for action in ("test-ct", "test-cpu", "verify", "qualify"):
            jobs = {job.name: job for job in q.plan(action, self.out)}
            self.assertIn("-DWF_CT=ON", jobs["ct-configure"].argv)
            self.assertEqual(jobs["ct-build"].requires, ("ct-configure",))
            self.assertEqual(jobs["ct-native"].requires, ("ct-build",))
            self.assertIn("--no-tests=error", jobs["ct-native"].argv)
            self.assertEqual(
                set(jobs["ct-reference"].requires), {"ct-native", "installed-identity"}
            )
            self.assertTrue(
                Path(jobs["ct-reference"].argv[-1]).is_relative_to(self.out / "ct")
            )

    def test_cpu_qualifies_installed_binding_and_grid(self):
        for action in ("test-cpu", "verify", "qualify"):
            jobs = {job.name: job for job in q.plan(action, self.out)}
            self.assertIn("grid_test", jobs["ct-build"].argv)
            self.assertIn("wf_solver", jobs["ct-build"].argv)
            self.assertIn("ct-build", jobs["profiles"].requires)
            self.assertEqual(
                "--bare-runtime" in jobs["profiles"].argv, action == "qualify"
            )
            self.assertEqual(
                set(jobs["grid-reference"].requires),
                {"grid-native", "installed-identity"},
            )
        self.assertNotIn(
            "grid_test",
            next(
                job for job in q.plan("test-ct", self.out) if job.name == "ct-build"
            ).argv,
        )

    def test_frozen_pin_is_mandatory_on_reference_only(self):
        target = (
            "tests/test_core_distribution.py::test_installed_core_matches_frozen_source"
        )
        with patch.dict(
            "os.environ",
            {
                "ACTIVE_REFERENCE_PYTHON": "/pin/python",
                "REFERENCE_PYTHON": "/historical/python",
                "SCIENCE_PYTHON": "/candidate/python",
            },
        ):
            for action in ("test-cpu", "verify", "qualify"):
                jobs = {job.name: job for job in q.plan(action, self.out)}
                cli = jobs["cli-cpu"]
                original = jobs["cli-frozen-core"]
                self.assertEqual(original.argv[0], "/pin/python")
                self.assertIn(target, original.argv)
                self.assertNotIn("--deselect", original.argv)
                self.assertIn("--junitxml", original.argv)
                self.assertEqual(cli.argv[0], "/candidate/python")
                if action in ("verify", "qualify"):
                    self.assertEqual(
                        jobs["cli-reference"].argv[0], "/historical/python"
                    )
                self.assertEqual(
                    [
                        cli.argv[i + 1]
                        for i, arg in enumerate(cli.argv)
                        if arg == "--deselect"
                    ],
                    [
                        target,
                        "tests/test_colab_spiral.py::test_colab_native_export_and_resume",
                    ],
                )
                if action == "qualify":
                    self.assertIn(
                        "tests/test_colab_spiral.py::test_colab_native_export_and_resume",
                        jobs["cuda-cli"].argv,
                    )
                self.assertIn("installed-identity", cli.requires)

    def test_dry_plan_does_not_create_directory_or_claim_success(self):
        with patch.dict(os.environ, {}, clear=True):
            result = q.campaign("qualify", self.out, True)
        self.assertEqual(result["status"], "NOT_RUN")
        self.assertFalse(self.out.exists())
        self.assertEqual(
            {option for j in result["plan"] for option in j["missing"]},
            {"CORE", "CLI", "WINDING_FIELD_CLI_IMAGE"},
        )

    def test_missing_input_is_blocked_without_running_child(self):
        job = q.Check("needs-input", ("unused",), missing=("CLI",))
        with patch.object(q.subprocess, "run", side_effect=AssertionError):
            self.assertEqual(q.execute(job, self.root, {}, "head")["status"], "BLOCKED")

    def test_campaign_preserves_failed_and_unrelated_checks(self):
        commands = [
            q.Check("fail", (sys.executable, "-c", "raise SystemExit(2)")),
            q.Check("dependent", ("unused",), requires=("fail",)),
            q.Check("independent", (sys.executable, "-c", "print(42)")),
        ]
        with patch.object(q, "plan", return_value=commands):
            result = q.campaign("verify", self.out)
            with self.assertRaises(FileExistsError):
                q.campaign("verify", self.out)
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["counts"], {"PASS": 1, "BLOCKED": 1, "FAIL": 1})
        self.assertEqual(result["results"]["fail"]["exit"], 2)
        self.assertEqual(
            result["results"]["independent"]["sha256"],
            q.digest(self.out / "independent.log"),
        )
        self.assertEqual(
            json.loads((self.out / "result.json").read_text())["status"], "FAIL"
        )
        self.assertFalse((self.out / "dependent.log").exists())

    def test_empty_failed_or_skipped_suites_never_pass(self):
        report = self.root / "suite.xml"
        for body, expected in [
            ("", "FAIL"),
            ("<testcase/>", "PASS"),
            ("<testcase><failure/></testcase>", "FAIL"),
            ("<testcase><skipped/></testcase>", "INCONCLUSIVE"),
        ]:
            report.write_text(
                f'<testsuites><testsuite tests="{body.count("<testcase")}" errors="0" '
                f'failures="{body.count("<failure")}" skipped="{body.count("<skipped")}">'
                f"{body}</testsuite></testsuites>"
            )
            self.assertEqual(q.junit_status(report), expected)

    def test_strict_precision_rejects_wrong_backend_and_repeated_dtype(self):
        for folder, device, kernel, dtypes, expected in (
            ("valid", "cuda:0", "fused", ("float32", "float64"), "PASS"),
            ("fallback", "cuda:0", "eager", ("float32", "float64"), "FAIL"),
            ("repeated", "cuda:0", "fused", ("float64", "float64"), "FAIL"),
            ("cpu", "cpu", "fused", ("float32", "float64"), "FAIL"),
        ):
            out = self.root / folder
            out.mkdir()
            report = json.dumps(
                {
                    "passed": True,
                    "hardware": {"device": device},
                    "kernel": kernel,
                    "cases": [{"dtype": dtype, "passed": True} for dtype in dtypes],
                }
            )
            check = q.Check(
                "cuda-fused",
                (sys.executable, "-c", f"print({report!r})"),
                backend="cuda",
            )
            self.assertEqual(q.execute(check, out, {}, "head")["status"], expected)

    def test_partial_reference_cannot_pass_full_gate(self):
        path = self.root / "cli-reference"
        path.mkdir()
        (path / "assessment.json").write_text(
            json.dumps(
                {"status": "PASS", "cpu": "PASS", "full_comparison": "INCONCLUSIVE"}
            )
        )
        check = q.Check("cli-reference", (sys.executable, "-c", "pass"), backend="cuda")
        self.assertEqual(
            q.execute(check, self.root, {}, "head")["status"], "INCONCLUSIVE"
        )

    def test_source_change_is_inconclusive(self):
        command = q.Check("ok", (sys.executable, "-c", "pass"))
        with (
            patch.object(q, "plan", return_value=[command]),
            patch.object(q, "git", side_effect=["old", "", "new"]),
        ):
            result = q.campaign("verify", self.out)
        self.assertEqual(result["status"], "INCONCLUSIVE")
        self.assertTrue(result["unverified_tree"])

    def test_partial_matrix_blocks_release(self):
        self.root.joinpath("state.json").write_text(
            json.dumps(
                {
                    "phase": "P01",
                    "checks": {},
                    "integrated_candidate": {"component_trees": {}},
                }
            )
        )
        self.root.joinpath("compatibility.csv").write_text(
            "operation_id,C_contract,C_UI_API_MCP,C_execution,C_science\nx,PASS,PASS,PASS,NOT_RUN\n"
        )
        gaps = q.matrix_gaps(self.root)
        self.assertTrue(
            {
                "x:C_science",
                "first open phase P01",
                "component trees changed",
                "multigpu",
            }
            <= set(gaps)
        )

    def test_junit_rejects_missing_or_contradictory_counts_and_invalid_shape(self):
        report = self.root / "suite.xml"
        case = '<testcase name="only"/>'
        suite = f'<testsuite tests="1" errors="0" failures="0" skipped="0">{case}</testsuite>'
        for xml in (
            f'<testsuites><testsuite tests="5" errors="2" failures="1" skipped="1">{case}</testsuite></testsuites>',
            f"<foo>{case}</foo>",
            f"<testsuite>{case}</testsuite>",
            f'<testsuites tests="2">{suite}</testsuites>',
            f"<testsuites>{suite}{case}</testsuites>",
            suite.replace('errors="0"', 'errors="1"'),
            suite.replace('failures="0"', 'failures="-1"'),
            suite.replace('skipped="0"', 'skipped="1"'),
            suite.replace('tests="1"', 'tests="2"'),
        ):
            with self.subTest(xml=xml):
                report.write_text(xml)
                self.assertEqual(q.junit_status(report), "FAIL")
        report.write_text(f'<testsuites tests="2">{suite}{suite}</testsuites>')
        self.assertEqual(q.junit_status(report), "PASS")

    def test_skipped_cases_are_visible_in_receipt(self):
        report = self.root / "suite.xml"
        report.write_text(
            '<testsuites><testsuite tests="2" errors="0" failures="0" skipped="2">'
            '<testcase name="device"><skipped message="CUDA required"/></testcase>'
            '<testcase name="ownership"><skipped message="root required"/></testcase>'
            "</testsuite></testsuites>"
        )
        command = q.Check(
            "suite", (sys.executable, "-c", "pass", "--junitxml", str(report))
        )
        result = q.execute(command, self.root, {}, "head")
        self.assertEqual(result["status"], "INCONCLUSIVE")
        self.assertEqual(
            [k["reason"] for k in result["skipped_tests"]],
            ["CUDA required", "root required"],
        )

    def test_child_cannot_inherit_selectors_or_enable_historical_launcher(self):
        settings = {
            "PYTEST_ADDOPTS": "-k passing --deselect=tests/test_bad.py",
            "PYTEST_PLUGINS": "test_filter",
            "MATRIX_NATIVE_APP": "/unwanted",
            "MATRIX_NATIVE_RECIPE": "historical",
            "WINDING_SLIM_BACKEND": "flatboi",
            "WINDING_REQUIRE_FLATBOI": "1",
            "WINDING_FLATBOI_APP_RUN": "/unwanted",
        }
        code = f"import os; assert not set(os.environ).intersection({list(settings)!r})"
        command = q.Check("env", (sys.executable, "-c", code))
        with patch.dict(os.environ, settings):
            result = q.execute(command, self.root, {}, "head")
        self.assertEqual(result["status"], "PASS")

    def test_saved_export_requires_real_cuda_in_hardware_campaigns(self):
        case = "tests/test_run_sheet_export.py::test_saved_run_defaults_to_the_render_ct_sheet_route"
        for action in ("test-cuda", "qualify"):
            job = next(j for j in q.plan(action, self.out) if j.name == "cuda-cli")
            self.assertEqual(job.backend, "cuda")
            self.assertIn(case, job.argv)
            self.assertIn(
                "tests/test_colab_spiral.py::test_colab_native_export_and_resume",
                job.argv,
            )

    def test_installed_clients_require_matching_candidate(self):
        with patch.dict(
            os.environ,
            SCIENCE_PYTHON="/science/bin/python",
            REFERENCE_PYTHON="/baseline/bin/python",
        ):
            for action in ("qualify", "test-cpu", "test-cuda", "test-resume"):
                jobs = {j.name: j for j in q.plan(action, self.out)}
                self.assertEqual(
                    jobs["installed-identity"].argv,
                    (
                        "/science/bin/python",
                        "-I",
                        "tools/installed_identity.py",
                        "--root",
                        str(q.ROOT),
                    ),
                )
                for name in jobs.keys() & {
                    "cli-cpu",
                    "cli-resume",
                    "sdk-cli",
                    "cuda-slim",
                    "cuda-cli",
                }:
                    self.assertIn("installed-identity", jobs[name].requires)
            reference = next(
                j for j in q.plan("verify", self.out) if j.name == "cli-reference"
            )
            self.assertEqual(reference.argv[0], "/baseline/bin/python")

    def test_only_explicit_historical_gap_can_be_separated_from_candidate(self):
        data = {
            "status": "INCONCLUSIVE",
            "cpu": "PASS",
            "cuda": "PASS",
            "candidate_comparison": "PASS",
            "historical_slim": "NOT_RUN",
            "full_comparison": "INCONCLUSIVE",
            "outstanding": ["historical native SLIM golden"],
        }
        folder = self.root / "cli-reference"
        folder.mkdir()
        (folder / "assessment.json").write_text(json.dumps(data))
        command = q.Check(
            "cli-reference",
            (sys.executable, "-c", "raise SystemExit(2)"),
            backend="cuda",
        )
        result = q.execute(command, self.root, {}, "head")
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["assessment"]["full_comparison"], "INCONCLUSIVE")
        for changes in (
            {"cuda": "NOT_RUN"},
            {"candidate_comparison": "INCONCLUSIVE"},
            {"cpu": "FAIL"},
            {"outstanding": ["other issue"]},
            {"historical_slim": "FAIL"},
        ):
            with self.subTest(changes=changes):
                self.assertEqual(
                    q.reference_status(data | changes, "cuda", 2), "INCONCLUSIVE"
                )

    def test_matrix_requires_current_unique_operations_and_hashed_receipts(self):
        head = q.git("rev-parse", "HEAD")
        trees = json.loads((q.ROOT / "provenance/import.json").read_text())[
            "active_trees"
        ]
        state = {
            "phase": "P12",
            "integrated_candidate": {"monorepo": head, "component_trees": trees},
            "checks": {},
        }
        for name in (
            "real-scroll-qualification",
            "macos-arm64",
            "playwright-oidc-stack",
            "gpu-slim-hardware",
            "multigpu",
        ):
            receipt = self.root / (name + ".json")
            receipt.write_text(
                json.dumps({"candidate": head, "check": name, "status": "PASS"})
            )
            state["checks"][name] = {
                "status": "PASS",
                "revision": head,
                "artifacts": {receipt.name: q.digest(receipt)},
            }
        self.root.joinpath("compatibility.csv").write_text(
            "operation_id,C_contract,C_UI_API_MCP,C_execution,C_science\nx,PASS,PASS,PASS,PASS\n"
        )
        contract = self.root / "deploy/candidate/cli-contract.snapshot.json"
        contract.parent.mkdir(parents=True)
        lock = contract.with_name("runtime.lock.json")
        runtime = {
            "revision": head,
            "variant": "cuda",
            "contract_digest": "a" * 64,
            "core": {"source_tree": trees["core"]},
            "cli": {"source_tree": trees["cli"]},
        }
        lock.write_text(json.dumps(runtime))

        def gaps(cases=1, identity=runtime):
            contract.write_text(
                json.dumps(
                    {
                        "operations": [{"operation_id": "x"}] * cases,
                        "runtime_identity": identity,
                        "contract_digest": "a" * 64,
                    }
                )
            )
            self.root.joinpath("state.json").write_text(json.dumps(state))
            with patch.object(q, "STUDIO", self.root):
                return q.matrix_gaps(self.root)

        self.assertEqual(gaps(), [])
        stale = "Studio runtime does not match candidate"
        for change in (
            {"revision": "0" * 40},
            {"variant": "cpu"},
            {"contract_digest": "b" * 64},
            {"cli": {"source_tree": "1" * 40}},
            {"core": {"source_tree": "2" * 40}},
        ):
            with self.subTest(change=change):
                other = runtime | change
                lock.write_text(json.dumps(other))
                self.assertIn(stale, gaps(identity=other))
        lock.write_text(json.dumps(runtime | {"image_id": "changed"}))
        self.assertIn(stale, gaps())
        lock.unlink()
        self.assertIn(stale, gaps())
        lock.write_text(json.dumps(runtime))
        matrix = self.root / "compatibility.csv"
        original = matrix.read_text()
        matrix.write_text(
            original.replace("C_contract", "C_contract,C_contract").replace(
                "x,", "x,FAIL,", 1
            )
        )
        self.assertIn("invalid Studio matrix headers", gaps())
        for row in ["x,PASS,PASS,PASS,PASS,FAIL", "x,PASS,PASS,PASS"]:
            matrix.write_text(original.splitlines()[0] + "\n" + row + "\n")
            self.assertIn("invalid Studio matrix row width", gaps())
        matrix.write_text(original)
        self.root.joinpath("state.json").write_text(
            '{"phase":"P01",' + json.dumps(state)[1:]
        )
        with patch.object(q, "STUDIO", self.root):
            self.assertIn("invalid campaign state", q.matrix_gaps(self.root))
        self.assertIn("incomplete Studio inventory", gaps(2))
        state["integrated_candidate"]["monorepo"] = "stale"
        self.assertIn("monorepo revision changed", gaps())
        state["integrated_candidate"]["monorepo"] = head
        item = state["checks"]["multigpu"]
        item["revision"] = "stale"
        self.assertIn("multigpu", gaps())
        item["revision"] = head
        artifact = self.root / "multigpu.json"
        receipt = json.loads(artifact.read_bytes())
        log = self.root / "device.log"
        log.write_text("diagnostics")
        item["artifacts"][log.name] = q.digest(log)
        self.assertEqual(gaps(), [])
        for changes in (
            {"status": "FAIL"},
            {"candidate": "stale"},
            {"check": "macos-arm64"},
        ):
            with self.subTest(changes=changes):
                artifact.write_text(json.dumps(receipt | changes))
                item["artifacts"][artifact.name] = q.digest(artifact)
                self.assertIn("multigpu", gaps())
        artifact.write_text('{"status":"FAIL",' + json.dumps(receipt)[1:])
        item["artifacts"][artifact.name] = q.digest(artifact)
        self.assertIn("multigpu", gaps())
        artifact.write_text(json.dumps(receipt))
        item["artifacts"] = {log.name: q.digest(log)}
        self.assertIn("multigpu", gaps())
        conflicting = self.root / "failed.json"
        conflicting.write_text(json.dumps(receipt | {"status": "FAIL"}))
        item["artifacts"] = {f.name: q.digest(f) for f in [artifact, conflicting]}
        self.assertIn("multigpu", gaps())
        for path, expected in [
            ("no-such-file.json", "hash absent"),
            ("missing.json", q.digest(artifact)),
            (artifact.name, "0" * 64),
            (str(artifact), q.digest(artifact)),
            ("../" + self.root.name + "/" + artifact.name, q.digest(artifact)),
        ]:
            with self.subTest(path=path):
                item["artifacts"] = {path: expected}
                self.assertIn("multigpu", gaps())
