import ast
import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.qualification import qualification as q


def gpu_measurement(head):
    # Synthetic receipt for parser tests only. Never dispatch this as a GPU job.
    devices = {
        f"cuda:{i}": {"uuid_sha256": str(i) * 64, "model": "test"} for i in range(2)
    }
    trials = []
    for width, first, last in ((1, 0, 3), (2, 0, 3), (1, 0, 1), (2, 1, 3)):
        used = list(devices)[:width]
        trials.append(
            {
                "start_checkpoint": str(first) * 64,
                "end_checkpoint": str(last) * 64,
                "sweeps": list(range(first, last + 1)),
                "status": "CHECKPOINTED_STOP" if last == 1 else "SWEEP_BUDGET_REACHED",
                "local_solves_converged": True,
                "solves": {key: (last - first) * 12 // width for key in used},
                "peak_allocated_bytes": {key: 1024 for key in used},
                "elapsed": 1.0,
                "field_sha256": str(last) * 64,
            }
        )
    return {
        "candidate": head,
        "cuda": "test",
        "torch": "test",
        "devices": devices,
        "trials": trials,
        "field_sha256": "3" * 64,
    }


class Qualification(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "new"

    def test_release_cpu_replays(self):
        jobs = {j.name: j for j in q.plan("qualify", self.out)}
        self.assertIn("--recorded", jobs["recorded-cpu"].argv)
        self.assertIn("--ci", jobs["exact-cpu"].argv)
        self.assertIn("@../../tests/data/cli-regressions.txt", jobs["cli-replay"].argv)
        for name in ("recorded-cpu", "exact-cpu", "cli-replay", "host-routes"):
            self.assertEqual(jobs[name].requires, ("installed-identity",))
            self.assertEqual(jobs[name].backend, "cpu")
        cpu = {j.name: j for j in q.plan("verify-release-cpu", self.out)}
        self.assertTrue(all(j.backend == "cpu" for j in cpu.values()))
        for name in (
            "exact-cpu",
            "recorded-cpu",
            "cli-replay",
            "host-routes",
            "operation-science",
            "geometry-reference",
            "correction-reference",
            "chart-reference",
            "isolated-products",
            "engine-build",
            "engine-ctest",
            "native-capacity",
            "native-qual-capacity",
            "native-recovery-faults",
            "session-capacity",
            "notebook-workflow",
            "tile-readers",
            "tile-product",
            "quant-tools",
        ):
            self.assertEqual(cpu[name], jobs[name])
        self.assertIn("workflow_surface_app", cpu["ct-build"].argv)
        self.assertIn("sprezzatura", cpu["ct-build"].argv)
        report = self.root / "replay.xml"
        for count in (241, 242, 243):
            report.write_text(
                f'<testsuite tests="{count}" failures="0" errors="0" skipped="0">'
                + "<testcase/>" * count
                + "</testsuite>"
            )
            self.assertEqual(
                q.junit_status(report, expected_tests=242),
                "PASS" if count == 242 else "FAIL",
            )

    def test_fresh_campaign(self):
        original = q.git
        with patch.object(q, "git") as git:
            git.side_effect = lambda *args: (
                "" if args[0] == "status" else original(*args)
            )
            q.init_evidence(self.out)
            self.assertRaises(FileExistsError, q.init_evidence, self.out)
            self.assertRaises(ValueError, q.init_evidence, q.ROOT / "records")
        state = json.loads((self.out / "state.json").read_text())
        self.assertFalse(state["qualified"])
        self.assertEqual(state["phase"], "P01")
        self.assertEqual(
            state["integrated_candidate"]["monorepo"], q.git("rev-parse", "HEAD")
        )
        gaps = q.matrix_gaps(self.out)
        self.assertNotIn("monorepo revision changed", gaps)
        self.assertNotIn("component trees changed", gaps)
        self.assertIn("multigpu", gaps)
        self.assertIn("first open phase P01", gaps)
        self.assertEqual(sum(":C_" in gap for gap in gaps), 240)
        with patch.object(q, "git", return_value="dirty"):
            self.assertRaises(ValueError, q.init_evidence, self.root / "dirty")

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
                "cuda-cudss-direct",
                "cuda-notebook",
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
            self.assertIn("-DWF_WORKFLOW=ON", jobs["ct-configure"].argv)
            self.assertIn("workflow_arrays_test", jobs["ct-build"].argv)
            self.assertEqual(
                jobs["ct-zarr"].requires, ("ct-build", "installed-identity")
            )
            self.assertEqual(
                jobs["ct-zarr"].argv[-2:],
                (
                    "tests/integration/native_zarr.py",
                    str(self.out / "ct/engine/tests/workflow_arrays_test"),
                ),
            )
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
            self.assertEqual(jobs["portable-cpu"].requires, ("installed-identity",))
            self.assertIn("--portable", jobs["portable-cpu"].argv)
            self.assertNotIn("--recorded", jobs["portable-cpu"].argv)
            self.assertIn("grid_test", jobs["ct-build"].argv)
            self.assertIn("wf_solver", jobs["ct-build"].argv)
            crops = jobs["native-crops"]
            self.assertEqual(crops.requires, ("ct-build", "installed-identity"))
            self.assertIn("-I", crops.argv)
            self.assertIn("pythonpath=", crops.argv)
            for kernel in ("geometry", "qual"):
                self.assertIn(f"-DWF_{kernel.upper()}=ON", jobs["ct-configure"].argv)
                self.assertIn(f"wf_{kernel}", jobs["ct-build"].argv)
                self.assertIn(f"tests/test_{kernel}_native.py", crops.argv)
            self.assertIn("field_test", jobs["ct-build"].argv)
            self.assertEqual(jobs["field-native"].requires, ("ct-build",))
            self.assertIn("--no-tests=error", jobs["field-native"].argv)
            for target, test in q.FIELD_NATIVE.items():
                self.assertIn(target, jobs["ct-build"].argv)
                self.assertRegex(test, jobs["field-native"].argv[-1])
            for name, script in q.FIELD_SUITES.items():
                self.assertEqual(
                    jobs[name].requires,
                    ("field-native", "installed-identity")
                    + (("native",) if name == "field-pipeline" else ()),
                )
                expected = ("-I", script)
                if name == "scientific-sdk":
                    expected += ("--sheets",)
                self.assertEqual(jobs[name].argv[1:], expected)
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

    def test_field_suites_cover_sdk_scripts_only(self):
        # Separate campaigns, a helper imported by native_prepared, and a
        # root unittest. These can't be run as standalone field suites.
        separate = {
            "tests/integration/native_ct.py",
            "tests/integration/native_zarr.py",
            # The extracted solver and model worker run in workflow-sdk-package.
            "tests/integration/native_inference_chain.py",
            "tests/integration/native_grid.py",
            "tests/integration/native_prepared.py",
            "tests/integration/native_observation.py",
            "tests/unit/native_certificate_test.py",
        }
        scripts = {
            path.relative_to(q.ROOT).as_posix()
            for path in (q.ROOT / "tests/integration").glob("native_*.py")
        }
        suites = set(q.FIELD_SUITES.values())
        self.assertEqual(
            q.FIELD_SUITES["field-reference"], "tests/integration/native_field.py"
        )
        self.assertEqual(
            q.FIELD_SUITES["field-pipeline"],
            "tests/integration/native_field_pipeline.py",
        )
        self.assertEqual(
            q.FIELD_SUITES["sdk-notebook"], "tests/integration/sdk_notebook.py"
        )
        self.assertEqual(
            q.FIELD_SUITES["scientific-sdk"], "tests/integration/scientific_sdk.py"
        )
        self.assertEqual(
            q.FIELD_SUITES["cudss-reference"], "tests/integration/cudss_direct.py"
        )
        self.assertFalse(scripts - separate - suites)
        self.assertFalse(suites & separate)
        package = (q.ROOT / "tests/scripts/check-cpp-package.sh").read_text()
        self.assertIn("tests/integration/native_inference_chain.py", package)

    def test_field_sdk_ci_collects_all_results_without_masking_failures(self):
        for failure in (None, "tests/integration/native_field.py"):
            results = [
                SimpleNamespace(returncode=int(script == failure))
                for script in q.FIELD_SUITES.values()
            ]
            with (
                patch.object(
                    sys, "argv", ["tools/qualification/qualification.py", "field-sdk"]
                ),
                patch.object(q.subprocess, "run", side_effect=results) as run,
                patch("builtins.print"),
            ):
                self.assertEqual(q.main(), int(failure is not None))
            self.assertEqual(
                [call.args[0] for call in run.call_args_list],
                [[sys.executable, "-I", script] for script in q.FIELD_SUITES.values()],
            )

    def test_field_gpu_uses_the_candidate_library_and_installed_sdk(self):
        for action in ("test-cuda", "test-multigpu", "qualify"):
            jobs = {job.name: job for job in q.plan(action, self.out)}
            self.assertIn("-DWF_CUDA=ON", jobs["cuda-field-configure"].argv)
            self.assertIn("wf_cuda", jobs["cuda-field-build"].argv)
            self.assertIn("wf_solver", jobs["cuda-field-build"].argv)
            self.assertEqual(
                jobs["cuda-field"].requires, ("cuda-field-build", "installed-identity")
            )
            library = str(self.out / "field-cuda/libwf_cuda.so")
            self.assertEqual(jobs["cuda-field"].argv[1], "-I")
            self.assertIn(library, jobs["cuda-field"].argv)
            self.assertEqual("cuda-field-multi" in jobs, action != "test-cuda")
            if action != "test-cuda":
                self.assertEqual(jobs["cuda-field-multi"].argv[1], "-I")
                self.assertIn(library, jobs["cuda-field-multi"].argv)
                self.assertEqual(jobs["cuda-field-multi"].requires, ("cuda-field",))

    def test_field_suites_pin_the_matching_host_library(self):
        cpu = (
            "ct/libwf_solver.dylib"
            if sys.platform == "darwin"
            else "ct/libwf_solver.so"
        )
        gpu = "field-cuda/libwf_solver.so"
        jobs = {job.name: job for job in q.plan("qualify", self.root)}
        with (
            patch.dict(os.environ, WF_SOLVER_LIBRARY="/stale.so"),
            patch.object(
                q.subprocess, "run", return_value=SimpleNamespace(returncode=0)
            ) as run,
        ):
            for name in (
                *q.FIELD_SUITES,
                "cuda-field",
                "cuda-field-multi",
                "cuda-notebook",
            ):
                job = jobs[name]
                prior = {dep: {"status": "PASS"} for dep in job.requires}
                self.assertEqual(
                    q.execute(job, self.root, prior, "head")["status"], "PASS"
                )
                expected = self.root / (cpu if name in q.FIELD_SUITES else gpu)
                self.assertEqual(
                    run.call_args.kwargs["env"]["WF_SOLVER_LIBRARY"], str(expected)
                )

                if name == "cuda-notebook":
                    env = run.call_args.kwargs["env"]
                    self.assertEqual(
                        env["WF_CUDA_LIBRARY"],
                        str(self.root / "field-cuda/libwf_cuda.so"),
                    )
                    self.assertEqual(env["WINDING_REQUIRE_CUDA"], "1")
                    self.assertEqual(job.requires, ("cuda-field", "installed-identity"))
                    self.assertEqual(
                        job.argv[1:],
                        ("-I", "tests/integration/sdk_notebook.py", "--cuda-export"),
                    )

    def test_cli_profiles_cover_all_exclusions(self):
        jobs = {j.name: j for j in q.plan("qualify", self.out)}
        cpu = jobs["cli-cpu"].argv
        excluded = [cpu[i + 1] for i, a in enumerate(cpu) if a == "--deselect"]
        self.assertEqual(len(excluded), len(set(excluded)))
        self.assertEqual(q.CLI_TOTAL - len(excluded), 4064)
        self.assertEqual(len(q.CLI_CASES["cli-historical"]), 47)
        self.assertEqual(len(q.CLI_CASES["cuda-cli"]), 6)
        self.assertIn(
            "tests/test_slim_cuda.py::test_disconnected_chart_batch_matches_reference",
            jobs["cuda-cli"].argv,
        )
        self.assertNotIn(
            "tests/test_flattening_matrix.py::test_cli_matrix_ct_xyz_keys_and_completed_resume[sheet-lscm]",
            excluded,
        )
        for name, cases in q.CLI_CASES.items():
            if name in q.CLI_PROFILES:
                self.assertIn("check-" + name, jobs)
                profile = q.plan(name, self.out)
                self.assertEqual(
                    [j.name for j in profile], ["installed-identity", name]
                )
                self.assertEqual(profile[1].requires, ("installed-identity",))
                job = profile[1]
            else:
                job = jobs[name]
            for case in cases:
                self.assertIn(case, excluded)
                self.assertIn(case, job.argv)

    def test_all_source_archive_builds_use_the_packaging_environment(self):
        # These tests run "python -m build" without build isolation.
        paths = {
            path.relative_to(q.CLI).as_posix()
            for path in (q.CLI / "tests").glob("test_*.py")
            if "--sdist" in path.read_text()
        }
        selected = q.CLI_CASES["cli-sdist"]
        self.assertEqual({case.split("::")[0] for case in selected}, paths)
        self.assertEqual(len(selected), 2)
        with patch.dict(os.environ, SCIENCE_PYTHON="/locked/science/python"):
            job = next(
                j
                for j in q.plan("verify-release-cpu", self.out)
                if j.name == "cli-sdist"
            )
            self.assertEqual(job.argv[0], sys.executable)

    def test_cli_rejects_missing_cpu_and_cuda_coverage(self):
        xml = self.root / "selected.xml"

        def submit(name, cases):
            entries = ""
            for case in cases:
                path, test = case.split("::")
                module = path.removesuffix(".py").replace("/", ".")
                entries += f'<testcase classname="{module}" name="{test}"/>'
            xml.write_text(
                f'<testsuite tests="{len(cases)}" errors="0" failures="0" skipped="0">{entries}</testsuite>'
            )
            return q.cli_junit_status(name, xml, [])

        cuda = next(j for j in q.plan("test-cuda", self.out) if j.name == "cuda-cli")
        selections = [arg for arg in cuda.argv if arg.startswith("tests/")]
        self.assertEqual(len(selections), 12)
        for method in ("sigint", "stop-file"):
            self.assertIn(
                "tests/test_native_cli.py::test_actual_cli_cancellation_preserves_checkpoints_and_resumes["
                + method
                + "]",
                selections,
            )
        self.assertEqual(submit("cuda-cli", selections), "PASS")
        self.assertEqual(submit("cuda-cli", q.CLI_CASES["cuda-cli"]), "FAIL")
        with patch.object(q, "CLI_TOTAL", sum(map(len, q.CLI_CASES.values())) + 2):
            normal = ["tests/a.py::test_first", "tests/a.py::test_second"]
            self.assertEqual(submit("cli-cpu", normal), "PASS")
            self.assertEqual(submit("cli-cpu", normal[:1]), "FAIL")
            self.assertEqual(submit("cli-cpu", normal[:1] * 2), "FAIL")
            self.assertEqual(
                submit("cli-cpu", normal[:1] + q.CLI_CASES["cli-macos"]), "FAIL"
            )

    def test_profile_receipt_is_bound_to_revision_and_exact_cases(self):
        profile = "cli-ownership"
        folder = self.root / profile
        folder.mkdir()
        xml = folder / f"{profile}.xml"
        case = '<testcase classname="tests.test_container_layout" name="test_different_ownership_is_not_shared"/>'
        xml.write_text(
            f'<testsuite tests="1" errors="0" failures="0" skipped="0">{case}</testsuite>'
        )
        results = {}
        for job in q.plan(profile, folder):
            log = folder / (job.name + ".log")
            log.write_text("test log")
            results[job.name] = {
                "status": "PASS",
                "exit": 0,
                "sha256": q.digest(log),
                "argv": list(job.argv),
            }
        data = {
            "dirty": False,
            "candidate": "candidate",
            "status": "PASS",
            "action": profile,
            "results": results,
            "verifier_sha256": q.digest(Path(q.__file__)),
        }

        def publish():
            results[profile]["junit_sha256"] = q.digest(xml)
            report = folder / "result.json"
            report.write_text(json.dumps(data))
            (folder / "SHA256").write_text(q.digest(report) + "  result.json\n")

        publish()
        self.assertTrue(q.valid_cli_profile(folder, profile, "candidate"))
        self.assertFalse(q.valid_cli_profile(folder, profile, "other"))
        data["dirty"] = True
        publish()
        self.assertFalse(q.valid_cli_profile(folder, profile, "candidate"))
        data["dirty"] = False
        publish()
        original = xml.read_text()
        xml.write_text(original.replace("ownership", "different"))
        publish()
        self.assertFalse(q.valid_cli_profile(folder, profile, "candidate"))
        xml.write_text(
            original.replace('skipped="0"', 'skipped="1"').replace(
                "/>", "><skipped/></testcase>"
            )
        )
        publish()
        self.assertFalse(q.valid_cli_profile(folder, profile, "candidate"))
        xml.write_text(original)
        self.assertFalse(q.valid_cli_profile(folder, profile, "candidate"))
        publish()
        (folder / "installed-identity.log").write_text("changed")
        self.assertFalse(q.valid_cli_profile(folder, profile, "candidate"))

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
                    [case for cases in q.CLI_CASES.values() for case in cases],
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
            {"CORE", "CLI", "WINDING_FIELD_CLI_IMAGE", "CLI_PROFILE_RESULTS"},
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

    def test_multigpu_rejects_exit_only_or_contradictory_evidence(self):
        check = q.Check("multigpu", (sys.executable, "-c", "pass"), backend="multi-gpu")
        self.assertEqual(q.execute(check, self.root, {}, "head")["status"], "FAIL")
        self.assertTrue(q.valid_multigpu(gpu_measurement("head"), "head"))
        self.assertFalse(q.valid_multigpu(gpu_measurement("old"), "head"))
        for trial, change in (
            (0, {"field_sha256": "4" * 64}),
            (1, {"solves": {"cuda:0": 36}}),
            (1, {"solves": {"cuda:0": 18, "cuda:1": 17}}),
            (1, {"peak_allocated_bytes": {"cuda:0": 100, "cuda:1": 0}}),
            (1, {"elapsed": float("nan")}),
            (2, {"status": "SWEEP_BUDGET_REACHED"}),
            (3, {"start_checkpoint": "4" * 64}),
            (3, {"sweeps": [0, 1, 2, 3]}),
            (3, {"field_sha256": "5" * 64}),
            (3, {"local_solves_converged": False}),
        ):
            with self.subTest(change=change):
                data = gpu_measurement("head")
                data["trials"][trial].update(change)
                self.assertFalse(q.valid_multigpu(data, "head"))
        data = gpu_measurement("head")
        data["devices"]["cuda:1"] = data["devices"]["cuda:0"]
        self.assertFalse(q.valid_multigpu(data, "head"))

    def test_gpu_inventory_requires_two_distinct_physical_boards(self):
        boards = ["00000000-0000-0000-0000-00000000000" + str(n) for n in (1, 2, 3)]
        visible = boards[:2]
        torch = SimpleNamespace(
            version=SimpleNamespace(cuda="test"),
            cuda=SimpleNamespace(
                device_count=lambda: 2,
                get_device_properties=lambda i: SimpleNamespace(
                    uuid=visible[i], name="test"
                ),
            ),
        )
        with patch.object(
            q.subprocess,
            "check_output",
            return_value="".join(f"GPU-{d}\n" for d in boards[:2]),
        ):
            self.assertEqual(set(q.gpu_inventory(torch)), {"cuda:0", "cuda:1"})
            for other in (boards[0], boards[2]):
                visible[1] = other
                with self.assertRaises(RuntimeError):
                    q.gpu_inventory(torch)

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

    def test_science_cache_is_private_and_disposable(self):
        code = (
            "from pathlib import Path; import os; p = Path.home(); "
            "assert p != Path('caller'); "
            "assert Path(os.environ['XDG_CACHE_HOME']) == p / '.cache'; "
            "print(p); (p / '.cache/winding-field/ct').mkdir(parents=True)"
        )
        prior = {"installed-identity": {"status": "PASS"}}
        check = q.Check(
            "operation-science",
            (sys.executable, "-I", "-c", code),
            requires=("installed-identity",),
        )
        with patch.dict(os.environ, HOME="caller", XDG_CACHE_HOME="caller-cache"):
            result = q.execute(check, self.root, prior, "head")
        self.assertEqual(result["status"], "PASS")
        home = Path((self.root / result["log"]).read_text().strip())
        self.assertTrue(home.is_absolute())
        self.assertFalse(home.exists())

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
                        "tools/qualification/installed_identity.py",
                        "--root",
                        str(q.ROOT),
                    ),
                )
                for name in jobs.keys() & {
                    "cli-cpu",
                    "cli-resume",
                    "sdk-cli",
                    "cuda-slim",
                    "cuda-cudss-direct",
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

    def test_each_operation_names_a_distinct_installed_product_comparator(self):
        checks = json.loads(
            q._OPERATION_CHECKS.read_bytes(), object_pairs_hook=q._unique_fields
        )
        self.assertEqual(len(checks), 60)
        self.assertEqual(len(set(checks.values())), 60)
        for module in ("operation_science", "operation_research"):
            script = q.ROOT / f"tools/qualification/{module}.py"
            functions = {
                item.name
                for item in ast.parse(script.read_text()).body
                if isinstance(item, ast.FunctionDef)
            }
            for check in checks.values():
                owner, function, assertion = check.split(".")
                self.assertIn(owner, {"operation_science", "operation_research"})
                if owner == module:
                    self.assertIn(function, functions)
                    self.assertTrue(assertion)
        self.assertEqual(
            checks["wf.scroll_surface"],
            "operation_science.check_surface_maps.reduced_windows_match_full_resolution_maps",
        )

    def operation_fixtures(self, state, contract, lock, operations):
        """Synthetic release-validator inputs in the test temp directory only."""
        matrix = self.root / "compatibility.csv"
        state["campaign"] = "synthetic-campaign"
        state["operation_evidence"] = {
            "matrix_sha256": q.digest(matrix),
            "contract_sha256": q.digest(contract),
            "runtime_sha256": q.digest(lock),
            "receipts": {},
        }
        evidence = state["operation_evidence"]
        required = json.loads(q._OPERATION_CHECKS.read_bytes())
        runtime = json.loads(lock.read_bytes())

        def document(name, content):
            path = self.root / name
            path.write_text(json.dumps(content, sort_keys=True))
            return {"path": name, "sha256": q.digest(path)}

        for op in operations:
            product = self.root / (op + ".bin")
            product.write_bytes(op.encode())
            binding = {
                "candidate": runtime["revision"],
                "campaign": state["campaign"],
                "attempt": "test-" + op,
                "operation_id": op,
                "command": operations[op],
                "backend": "test",
                "skipped": False,
                "image_id": runtime["image_id"],
                "runtime_sha256": q.digest(lock),
                "contract_digest": runtime["contract_digest"],
                "status": "PASS",
                "products": {product.name: q.digest(product)},
            }
            verdict = dict(
                binding,
                schema="sprezzatura-operation-assessment-v1",
                reopened=True,
                checks={required[op]: "PASS"},
            )
            job = dict(
                binding,
                schema="sprezzatura-operation-execution-v1",
                exit=0,
                fallback=False,
                requested_backend="test",
                assessment=document(op + ".assessment.json", verdict),
            )
            evidence["receipts"][op] = document(op + ".job.json", job)

    def test_host_observations_and_checkpoints_cannot_replace_products(self):
        # Use a new, correctly hashed, unregistered file each time. No path
        # or previous digest can distinguish a renamed host record here.
        path = self.root / "unregistered.bin"
        routes = json.loads(
            (q.ROOT / "records/evidence/host-routes-60.json").read_bytes()
        )
        for data in (
            routes["operations"]["wf.assemble"],
            {"result": routes["extensions"]["wf.scroll_surface"]},
            {"status": "INCONCLUSIVE"},
            {"status": "PENDING"},
            {"status": "ROUTE_ONLY"},
            {"status": "PASS", "kind": "CLASSIFICATION"},
            {"status": "PASS", "kind": "ROUTE"},
            {"status": "PASS", "assessment": {"fallback": True}},
            {"status": "PASS", "assessment": {"skipped": True}},
            {"status": "PASS", "requested_backend": "native", "backend": "python"},
            {"status": "PASS", "results": [{"kind": "ROUTE"}]},
            {"status": "PASS", "result": {"checks": {"equivalence": "SKIP"}}},
            {"status": "PASS", "checks": [{"status": "SKIPPED"}]},
            {"status": "PASS", "checks": {"numerical_parity": False}},
            {"status": "PASS", "checks": {"surface": {"status": "BLOCKED"}}},
            {"status": "PASS", "checks": {"field": {"fallback": True}}},
            {"status": "PASS", "assessment": {"status": "UNVERIFIED"}},
            {"status": "CLASSIFICATION_ONLY"},
            {"status": "PAUSED"},
            {"status": "RUNNING"},
            {"status": "SWEEP_BUDGET_REACHED"},
            {"status": "CHECKPOINTED_STOP"},
            {"status": "NOT_RUN"},
            {"status": "BLOCKED"},
            {"status": "PARTIAL"},
            {"status": "INCOMPLETE"},
            {"status": "RESOURCE_UNAVAILABLE"},
            {"status": "ERROR"},
            {"status": "COMPLETE", "operations": [{"status": "PAUSED"}]},
            {"status": "COMPLETE", "operations": {"wf.run": {"status": "PAUSED"}}},
            {"status": "PASS", "observed": {"product": {"kind": "CHECKPOINT"}}},
            {"status": "PASS", "result": {"status": "skipped"}},
            {"status": "PASS", "results": [{"fallback": True}]},
            {"status": "PASS", "extensions": [{"observed": {"skipped": True}}]},
            {"status": "PASS", "response": {"status": "UV_READY_DIAGNOSTIC"}},
            {"status": "NATIVE_FINISHED_PENDING_QUALITY_VALIDATION"},
            {"status": "PASS", "product": {"status": "NOT_EVALUATED"}},
            {"status": "PASS", "result": {"status": " unmeasured "}},
            {"status": "PASS", "skipped": True},
            {"status": "PASS", "fallback": True},
            {"status": "PASS", "delivery_verified": False},
            {"status": "PASS", "observed": {"status": "PAUSED"}},
            {"operation_id": "wf.run", "host_path": "run", "status": "PASS"},
            [{"product": {"kind": "FILE_CHANGE"}}],
            {"group": "workflow", "rows": [], "inventory": {}},
            {"profile_checks_passed": True, "qualified": False},
            {"record_sha256": "a" * 64, "workspace_sha256": "b" * 64},
            *(
                {"kind": kind, "changes_sha256": "a" * 64}
                for kind in ("CHECKPOINT", "RESPONSE", "FILE_CHANGE")
            ),
            *(
                {"status": "PASS", "product": {"kind": kind}}
                for kind in ("CHECKPOINT", "RESPONSE", "FILE_CHANGE")
            ),
        ):
            with self.subTest(data=data):
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    q._operation_products(
                        self.root, {path.name: q.digest(path)}, set(), set(), set()
                    )
        path.write_text('{"status":"PAUSED","status":"COMPLETE"}')
        with self.assertRaisesRegex(ValueError, "duplicate evidence field"):
            q._operation_products(
                self.root, {path.name: q.digest(path)}, set(), set(), set()
            )
        # An earlier committed pause is compatible with a completed restart.
        path.write_text(
            json.dumps(
                {
                    "status": "COMPLETE",
                    "values": [0.1],
                    "history": [{"status": "PAUSED"}],
                }
            )
        )
        self.assertEqual(
            len(
                q._operation_products(
                    self.root, {path.name: q.digest(path)}, set(), set(), set()
                )
            ),
            1,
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
            result = {"candidate": head, "check": name, "status": "PASS"}
            artifacts = {}
            if name == "multigpu":
                measurement = gpu_measurement(head)
                gpu_log = self.root / "multigpu.log"
                gpu_log.write_text(json.dumps(measurement))
                artifacts[gpu_log.name] = q.digest(gpu_log)
                result.update(
                    name=name,
                    measurement=measurement,
                    backend="multi-gpu",
                    exit=0,
                    log=gpu_log.name,
                    sha256=artifacts[gpu_log.name],
                )
            receipt.write_text(json.dumps(result, sort_keys=True))
            artifacts[receipt.name] = q.digest(receipt)
            state["checks"][name] = {
                "status": "PASS",
                "revision": head,
                "artifacts": artifacts,
            }
        with (q.ROOT / "records/compatibility.csv").open() as current:
            reviewed = list(csv.DictReader(current))
        operations = {row["operation_id"]: row["host_path"] for row in reviewed}
        self.assertEqual(len(operations), 60)
        self.root.joinpath("compatibility.csv").write_text(
            "operation_id,C_contract,C_UI_API_MCP,C_execution,C_science\n"
            + "".join(f"{operation},PASS,PASS,PASS,PASS\n" for operation in operations)
        )
        contract = self.root / "deploy/candidate/cli-contract.snapshot.json"
        contract.parent.mkdir(parents=True)
        lock = contract.with_name("runtime.lock.json")
        runtime = {
            "revision": head,
            "variant": "cuda",
            "contract_digest": reviewed[0]["host_digest"],
            "image_id": "sha256:" + "a" * 64,
            "core": {"source_tree": trees["core"]},
            "cli": {"source_tree": trees["cli"]},
        }
        lock.write_text(json.dumps(runtime))

        def gaps(cases=1, identity=runtime):
            contract.write_text(
                json.dumps(
                    {
                        "operations": [
                            {
                                "operation_id": op,
                                "invocation": []
                                if path.startswith("winding_field.")
                                else path.split(),
                                "module": path
                                if path.startswith("winding_field.")
                                else None,
                            }
                            for op, path in operations.items()
                        ]
                        * cases,
                        "runtime_identity": identity,
                        "contract_digest": runtime["contract_digest"],
                    }
                )
            )
            self.root.joinpath("state.json").write_text(json.dumps(state))
            with patch.object(q, "STUDIO", self.root):
                return q.matrix_gaps(self.root)

        self.assertIn("missing or inconsistent operation evidence inventory", gaps())
        self.operation_fixtures(state, contract, lock, operations)
        self.assertEqual(gaps(), [])
        inventory = state.pop("operation_evidence")
        self.assertIn("missing or inconsistent operation evidence inventory", gaps())
        state["operation_evidence"] = inventory
        for key in ("matrix_sha256", "contract_sha256", "runtime_sha256"):
            pinned = inventory[key]
            inventory[key] = "0" * 64
            self.assertIn(
                "missing or inconsistent operation evidence inventory", gaps()
            )
            inventory[key] = pinned
        for op in ("wf.scroll_surface", "wf.scroll_plan"):
            problem = op + ":invalid operation evidence"
            ref = inventory["receipts"][op]
            execution = self.root / ref["path"]
            raw = execution.read_bytes()
            job = json.loads(raw)
            verdict = self.root / job["assessment"]["path"]
            original_verdict = verdict.read_bytes()
            product = self.root / next(iter(job["products"]))
            original_product = product.read_bytes()
            product.write_bytes(b"changed")
            self.assertIn(problem, gaps())
            product.unlink()
            alias = self.root / "alias"
            alias.write_bytes(original_product)
            product.symlink_to(alias)
            self.assertIn(problem, gaps())
            product.unlink()
            product.write_bytes(original_product)
            for changes in (
                {"exit": False},
                {"exit": 1},
                {"status": "NOT_RUN"},
                {"fallback": True},
                {"skipped": True},
                {"backend": "other"},
                {"observed": {"status": "SWEEP_BUDGET_REACHED"}},
                {"product": {"kind": "RESPONSE"}},
                {"command": "doctor"},
                {"campaign": "prior"},
                {"operation_id": "other"},
                {"image_id": "other"},
                {"runtime_sha256": "0" * 64},
                {"products": {}},
                {"attempt": "test-wf.assemble"},
            ):
                with self.subTest(operation=op, changes=changes):
                    execution.write_text(json.dumps(job | changes))
                    ref["sha256"] = q.digest(execution)
                    self.assertIn(problem, gaps())
            for changes in (
                {"status": "FAIL"},
                {"reopened": False},
                {"observed": {"status": "RUNNING"}},
                {"product": {"kind": "FILE_CHANGE"}},
                {"fallback": True},
                {"skipped": True},
                {"checks": {}},
                {"checks": {"content": "SKIP"}},
                {"checks": {"dispatch": "PASS", "route": "PASS"}},
                {
                    "checks": {
                        "operation_science.workflow.mapped_charts_in_work_database": "PASS"
                    }
                },
                {"operation_id": "other"},
                {"attempt": "prior"},
                {"products": {"unbound": "a" * 64}},
            ):
                verdict.write_text(json.dumps(json.loads(original_verdict) | changes))
                job["assessment"]["sha256"] = q.digest(verdict)
                execution.write_text(json.dumps(job))
                ref["sha256"] = q.digest(execution)
                self.assertIn(problem, gaps())
            # Refresh the entire chain, so the product role itself must fail.
            alias = self.root / (op + "-hardlink.bin")
            alias.hardlink_to(self.root / "wf.assemble.bin")
            control = self.root / (op + "-renamed.bin")
            control.write_bytes((self.root / "compatibility.csv").read_bytes())
            route = self.root / (op + "-report.json")
            route.write_text(
                json.dumps(
                    {
                        "schema": "sprezzatura-host-operation-replay-v2",
                        "status": "HOST_CHECKS_PASSED",
                    }
                )
            )
            replay = json.loads(
                (
                    q.ROOT / "records/evidence/host-products-checkpoints.json"
                ).read_bytes()
            )
            observations = []
            for kind in ("FILE_CHANGE", "RESPONSE", "CHECKPOINT"):
                row = next(
                    r
                    for r in replay["operations"]
                    if r.get("product", {}).get("kind") == kind
                )
                for part in (row, row["product"]):
                    name = f"{op}-part-{len(observations)}.bin"
                    (self.root / name).write_text(json.dumps(part))
                    observations.append(name)
            for name in (
                "compatibility.csv",
                "deploy/candidate/runtime.lock.json",
                "deploy/candidate/cli-contract.snapshot.json",
                "wf.assemble.bin",
                "wf.assemble.job.json",
                "wf.tifxyz.assessment.json",
                "multigpu.json",
                alias.name,
                control.name,
                route.name,
                *observations,
            ):
                products = {name: q.digest(self.root / name)}
                verdict.write_text(
                    json.dumps(json.loads(original_verdict) | {"products": products})
                )
                job["assessment"]["sha256"] = q.digest(verdict)
                execution.write_text(json.dumps(job | {"products": products}))
                ref["sha256"] = q.digest(execution)
                with self.subTest(operation=op, product=name):
                    self.assertIn(problem, gaps())
            verdict.write_bytes(original_verdict)
            execution.write_bytes(raw)
            ref["sha256"] = q.digest(execution)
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
            {"measurement": None},
            {"measurement": gpu_measurement("old")},
            {"exit": 1},
            {"exit": False},
            {"exit": 0.0},
            {"exit": None},
            {"backend": "cpu"},
            {"log": "device.log"},
            {"sha256": "0" * 64},
        ):
            with self.subTest(changes=changes):
                artifact.write_text(json.dumps(receipt | changes))
                item["artifacts"][artifact.name] = q.digest(artifact)
                self.assertIn("multigpu", gaps())
        raw = gpu_log.read_text()
        for altered in (
            raw.replace('"elapsed": 1.0', '"elapsed": 2.0'),
            raw.replace(
                '"local_solves_converged": true', '"local_solves_converged": 1'
            ),
            '{"cuda":"test",' + raw[1:],
        ):
            gpu_log.write_text(altered)
            item["artifacts"][gpu_log.name] = q.digest(gpu_log)
            artifact.write_text(json.dumps(receipt | {"sha256": q.digest(gpu_log)}))
            item["artifacts"][artifact.name] = q.digest(artifact)
            self.assertIn("multigpu", gaps())
        gpu_log.write_text(raw)
        artifact.write_text(json.dumps(receipt))
        item["artifacts"][artifact.name] = q.digest(artifact)
        del item["artifacts"][gpu_log.name]
        self.assertIn("multigpu", gaps())
        item["artifacts"][gpu_log.name] = q.digest(gpu_log)
        self.assertEqual(gaps(), [])
        artifact.write_text('{"status":"FAIL",' + json.dumps(receipt)[1:])
        item["artifacts"][artifact.name] = q.digest(artifact)
        self.assertIn("multigpu", gaps())
        artifact.write_text(json.dumps(receipt))
        item["artifacts"] = {log.name: q.digest(log)}
        self.assertIn("multigpu", gaps())
        conflicting = self.root / "failed.json"
        conflicting.write_text(json.dumps(receipt | {"status": "FAIL"}))
        item["artifacts"] = {
            f.name: q.digest(f) for f in [artifact, conflicting, gpu_log]
        }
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
