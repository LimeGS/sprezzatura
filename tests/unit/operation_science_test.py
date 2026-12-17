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

from tools.qualification.operation_science import (
    BASE_MATRIX,
    EXTERNAL,
    MATRIX,
    Replay,
    accept_group,
    checkpoint_recipe,
    field_chunks,
    fingerprints,
    group_record,
    isolated_group,
    main,
    matrix,
    observe_product,
    sha,
    validate_observation,
)


def interrupted_run(root):
    child = Replay()
    folder = root / "workflow"
    (folder / "run").mkdir()
    (folder / "run/RUN.json").write_bytes(b"{}")
    stage = folder / "run/PREPARED.json"
    stage.write_bytes(b"prepared")
    result = {
        "status": "PAUSED",
        "stages": {"prepare": {"receipt": stage.name, "sha256": sha(stage)}},
    }
    child.rows["run"].update(
        status="PASS",
        exit_code=0,
        stdout_sha256="a" * 64,
        observed={"status": "PAUSED"},
        product=observe_product("run", folder, {}, result),
    )
    return child


class OperationScienceTests(unittest.TestCase):
    def test_field_chunks_reopen_each_unique_manifest_member(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            path = folder / "chunk.bin"
            path.write_bytes(b"data")
            item = {"path": path.name, "bytes": 4, "sha256": sha(path)}
            checkpoint = folder / "CHECKPOINT.json"

            def check(chunks):
                checkpoint.write_text(json.dumps({"chunks": chunks}))
                return field_chunks(folder)

            self.assertEqual(check({"0": item}), {"0": item["sha256"]})
            (folder / "alias").symlink_to(path)
            for bad in (
                {},
                {"0": item, "1": item},
                {"0": dict(item, path="alias")},
                {"0": dict(item, bytes=0)},
                {"0": dict(item, sha256="a" * 64)},
            ):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    check(bad)
            path.write_bytes(b"swap")
            with self.assertRaisesRegex(ValueError, "invalid product file"):
                check({"0": item})

    def test_observation_kind_must_match_the_actual_file_changes(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "output").write_bytes(b"value")
            row = {"host_path": "doctor", "exit_code": 0, "stdout_sha256": "a" * 64}
            for before, expected, wrong in (
                ({}, "FILE_CHANGE", "RESPONSE"),
                (fingerprints(folder), "RESPONSE", "FILE_CHANGE"),
            ):
                product = observe_product("doctor", folder, before, {})
                self.assertEqual(product["kind"], expected)
                validate_observation(dict(row, product=product))
                for changed in (
                    {"kind": wrong},
                    {"kind": "COMPLETE"},
                    {"changed_files": 1 - product["changed_files"]},
                    {"checkpoint_sha256": {}},
                ):
                    with self.subTest(changed=changed), self.assertRaises(ValueError):
                        validate_observation(dict(row, product=product | changed))

    def test_mesh_checkpoint_requires_a_new_object_and_survives_later_changes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "continuation/surfaces/level-0/meshes"
            folder.mkdir(parents=True)
            mesh = folder / "first.obj"
            mesh.write_bytes(b"old")
            before = fingerprints(root)
            (folder / "journal.json").write_bytes(b"only metadata")
            result = {"status": "PAUSED"}
            with self.assertRaisesRegex(ValueError, "missing checkpoint"):
                observe_product("mesh", root, before, result)
            mesh.write_bytes(b"new")
            product = observe_product("mesh", root, before, result)
            expected = {str(mesh.relative_to(root)): sha(mesh)}
            mesh.write_bytes(b"later")
            self.assertEqual(product["checkpoint_sha256"], expected)

    def test_negative_dispatch_and_intermediate_outputs_cannot_pass(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            row = {"host_path": "render", "exit_code": 0, "stdout_sha256": "a" * 64}
            response = observe_product("render", folder, {}, {})
            with self.assertRaisesRegex(ValueError, "missing completed render"):
                validate_observation(
                    dict(row, observed={"status": "COMPLETE"}, product=response)
                )
            (folder / "output").write_bytes(b"value")
            product = observe_product("render", folder, {}, {})
            for key in ("fallback", "skipped"):
                with self.assertRaises(ValueError):
                    observe_product("render", folder, {}, {key: True})
            for observed in (
                {"fallback": True},
                {"skipped": True},
                {"status": "BLOCKED"},
                {"status": "CHECKPOINTED_STOP"},
                {"status": "PARTIAL"},
                {"status": "ERROR"},
                {"status": "FAIL"},
            ):
                with self.subTest(observed=observed), self.assertRaises(ValueError):
                    validate_observation(dict(row, observed=observed, product=product))

    def test_parent_reopens_immutable_checkpoint_even_with_new_workspace_digest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "workflow").mkdir()
            child = interrupted_run(root)
            (root / "workflow/run/PREPARED.json").write_bytes(b"substituted")
            record = group_record(child, "workflow", root)
            (root / "workflow.json").write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "changed checkpoint member"):
                accept_group(Replay(), "workflow", root)

    def test_interrupted_check_cannot_use_changed_or_stale_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "workflow"
            folder.mkdir()
            row = interrupted_run(root).rows["run"]
            saved = row["product"]["checkpoint_sha256"]
            self.assertEqual(set(saved), {"run/PREPARED.json", "run/RUN.json"})
            stage = folder / "run/PREPARED.json"
            result = {
                "status": "PAUSED",
                "stages": {"prepare": {"receipt": stage.name, "sha256": sha(stage)}},
            }
            before = fingerprints(folder)
            with self.assertRaisesRegex(ValueError, "missing checkpoint"):
                observe_product("run", folder, before, result)
            stage.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed stage"):
                observe_product("run", folder, before, result)
            self.assertNotEqual(saved["run/PREPARED.json"], sha(stage))

    def test_progress_and_sweep_checks_bind_real_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "batch-000010-test").mkdir()
            for name in ("STATUS.json", "LATEST.json", "batch-000010-test/stdout.log"):
                (root / name).write_bytes(b"example")
            before = fingerprints(root)
            result = {"status": "RUNNING"}
            product = observe_product("constant-sheet status", root, before, result)
            self.assertEqual(product["checkpoint_sha256"], before)
            (root / "LATEST.json").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "status changed"):
                observe_product("constant-sheet status", root, before, result)
            (root / "split").mkdir()
            checkpoint = root / "split/CHECKPOINT.json"
            checkpoint.write_bytes(b"before")
            before = fingerprints(root)
            result = {"status": "SWEEP_BUDGET_REACHED"}
            with self.assertRaisesRegex(ValueError, "missing checkpoint"):
                observe_product("prepared resume", root, before, result)
            checkpoint.write_bytes(b"after")
            product = observe_product("prepared resume", root, before, result)
            self.assertEqual(
                product["checkpoint_sha256"], {"split/CHECKPOINT.json": sha(checkpoint)}
            )

    def test_isolated_record_cannot_replace_campaign_or_be_counted_twice(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root / "workflow").mkdir()
            child = interrupted_run(root)
            child.errors.append({"group": "workflow", "error": "AssertionError"})
            record = group_record(child, "workflow", root)
            self.assertNotIn("profile_checks_passed", record)
            self.assertNotIn("qualified", record)
            (root / "workflow.json").write_text(json.dumps(record))
            suite = Replay()
            accept_group(suite, "workflow", root)
            for profile in ("all", "cpu"):
                report = suite.report(profile, {})
                self.assertEqual(report["counts"]["NOT_RUN"], 58)
                self.assertFalse(report["profile_checks_passed"])
                self.assertEqual(report["errors"], child.errors)
                self.assertEqual(report["isolated_groups"]["workflow"]["files"], 2)
                self.assertEqual(
                    report["observation_counts"],
                    {"FILE_CHANGE": 0, "CHECKPOINT": 1, "RESPONSE": 0},
                )
                self.assertFalse(report["qualified"])
                self.assertFalse(report["delivery_verified"])
                self.assertEqual(suite.rows["run"]["group"], "workflow")
                self.assertIn("pause_after_preparation", suite.rows["run"]["check"])
            with self.assertRaises(ValueError):
                accept_group(suite, "workflow", root)

    def test_isolated_record_rejects_mutated_product_or_identity_and_duplicate_rows(
        self,
    ):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "workflow").mkdir()
            product = root / "workflow/result"
            product.write_bytes(b"example")
            child = interrupted_run(root)
            record = group_record(child, "workflow", root)
            row = record["rows"][0]
            suite = Replay()
            for changed in (
                {"identity": {"python": "different"}},
                {"matrix_sha256": "a" * 64},
                {"runner_sha256": "a" * 64},
                {"group": "diagnostics"},
                {"rows": record["rows"] * 2},
                {"rows": [dict(record["rows"][0], operation_id="wf.doctor")]},
                {"rows": [dict(record["rows"][0], exit_code=1)]},
                {"rows": [dict(row, product={})]},
                {"rows": [dict(row, product=dict(row["product"], kind="FILE_CHANGE"))]},
                {
                    "rows": [
                        dict(row, product=dict(row["product"], checkpoint_sha256={}))
                    ]
                },
                {
                    "rows": [
                        dict(row, product=dict(row["product"], changes_sha256="z" * 64))
                    ]
                },
                {"rows": []},
                {"profile_checks_passed": True},
                {},
            ):
                if not changed:
                    product.write_bytes(b"changed")
                (root / "workflow.json").write_text(json.dumps(record | changed))
                with self.assertRaises(ValueError):
                    accept_group(suite, "workflow", root)
                self.assertEqual(suite.rows["run"]["status"], "NOT_RUN")
                self.assertFalse(suite.groups)

    def test_checkpoint_cannot_be_relabelled_or_promoted(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root / "workflow").mkdir()
            record = group_record(interrupted_run(root), "workflow", root)
            row = record["rows"][0]
            product = row["product"]
            file_only = dict(product, kind="FILE_CHANGE")
            del file_only["checkpoint_sha256"]
            for changes in (
                {"exit_code": False},
                {"observed": {"status": "RUNNING"}},
                {"observed": {}, "product": file_only},
                {"observed": {"status": "COMPLETE"}, "product": file_only},
                {"product": dict(product, changed_files=-1)},
                {"product": dict(product, changed_files=True)},
                {"product": dict(product, checkpoint_sha256={"other": "a" * 64})},
            ):
                with self.subTest(changes=changes):
                    mutated = dict(record, rows=[dict(row, **changes)])
                    (root / "workflow.json").write_text(json.dumps(mutated))
                    suite = Replay()
                    with self.assertRaises(ValueError):
                        accept_group(suite, "workflow", root)
                    self.assertEqual(suite.rows["run"]["status"], "NOT_RUN")

    def test_child_failure_does_not_credit_partial_output(self):
        with (
            TemporaryDirectory() as tmp,
            patch(
                "tools.qualification.operation_science.multiprocessing.get_context"
            ) as context,
            redirect_stderr(io.StringIO()),
        ):
            root = Path(tmp)
            (root / "matrix").mkdir()
            child = Replay()
            child.rows["run"].update(status="PASS", exit_code=0, stdout_sha256="b" * 64)
            (root / "matrix.json").write_text(
                json.dumps(group_record(child, "matrix", root))
            )
            context.return_value.Process.return_value.exitcode = 1
            suite = Replay()
            isolated_group(suite, matrix, root)
            context.assert_called_once_with("spawn")
            self.assertEqual(
                suite.errors, [{"group": "matrix", "error": "ChildProcessError"}]
            )
            self.assertEqual(suite.report("all", {})["counts"]["NOT_RUN"], 59)

    def test_active_matrix_is_an_extension_of_the_immutable_original(self):
        original = matrix()
        self.assertEqual(len(original), 59)
        self.assertNotIn("scroll surface", original)
        with TemporaryDirectory() as tmp:
            altered = Path(tmp) / "altered.csv"
            altered.write_bytes(BASE_MATRIX.read_bytes() + b"\n")
            with (
                patch("tools.qualification.operation_science.BASE_MATRIX", altered),
                self.assertRaisesRegex(ValueError, "historical operation matrix"),
            ):
                matrix()
            for name in (b"wf.scroll_surface", b"wf.scroll_plan"):
                altered.write_bytes(MATRIX.read_bytes().replace(name, b"wf.unreviewed"))
                with (
                    patch("tools.qualification.operation_science.MATRIX", altered),
                    self.assertRaisesRegex(ValueError, "candidate operation matrix"),
                ):
                    matrix()

    def test_scroll_progress_cannot_replace_a_terminal_result(self):
        cli = ModuleType("winding_field.cli")
        progress = {"shard": 0, "windows": 2, "of": 2, "air": 0}
        terminal = {"status": "READY", "manifest": "result.json"}
        with (
            patch.dict(sys.modules, {"winding_field.cli": cli}),
            redirect_stdout(io.StringIO()),
        ):
            for first in (progress, {"status": "FAILED"}):

                def invoke(*_, line=first):
                    print(json.dumps(line))
                    print(json.dumps(terminal))
                    return 0

                cli.main = invoke
                suite = Replay()
                if first == progress:
                    with suite.run("scroll surface") as result:
                        self.assertEqual(result, terminal)
                else:
                    with self.assertRaises(ValueError), suite.run("scroll surface"):
                        self.fail("invalid progress reached verification")
                    self.assertEqual(suite.extension["status"], "FAIL")

    def test_evidence_snapshots_are_independent(self):
        suite = Replay()
        cli = ModuleType("winding_field.cli")
        cli.main = lambda argv: 0
        evidence = {"recipe": "historical"}
        with (
            patch.dict(sys.modules, {"winding_field.cli": cli}),
            redirect_stdout(io.StringIO()),
        ):
            with suite.run("run", evidence=evidence):
                evidence["obj_sha256"] = "f" * 64
            with (
                self.assertRaises(AssertionError),
                suite.run("status", evidence=evidence),
            ):
                evidence["import_sha256"] = "c" * 64
                raise AssertionError("bad import")
        for name in ("run", "status"):
            self.assertEqual(suite.rows[name]["evidence"]["obj_sha256"], "f" * 64)
            self.assertNotIn("import_sha256", suite.rows[name]["evidence"])
        self.assertEqual(suite.rows["run"]["status"], "PASS")
        self.assertEqual(suite.rows["status"]["status"], "FAIL")

    def test_checkpoint_recipe_does_not_infer_from_filename(self):
        app = {"SPREZZATURA_CHECKPOINT_APP": "/cache/historical/AppRun"}
        self.assertEqual(checkpoint_recipe(app), "installed-2f89bfc9")
        key = "SPREZZATURA_CHECKPOINT_RECIPE"
        self.assertEqual(checkpoint_recipe({**app, key: "historical"}), "historical")
        for bad in ("", "auto", "historical-preview64", "installed"):
            with self.assertRaisesRegex(ValueError, "unknown checkpoint recipe"):
                checkpoint_recipe({**app, key: bad})
        with self.assertRaisesRegex(ValueError, "launcher required"):
            checkpoint_recipe({key: "historical"})

    def test_resource_refusal_records_category_without_leaking_raw_logs(self):
        suite = Replay()
        cli = ModuleType("winding_field.cli")
        raw = "private input path"
        result = {
            "status": "BLOCKED",
            "reasons": [{"code": "RAM_HEADROOM", "detail": raw}],
        }

        def refuse(argv):
            print(json.dumps(result))
            print(raw, file=sys.stderr)
            return 75

        cli.main = refuse
        log = io.StringIO()
        with patch.dict(sys.modules, {"winding_field.cli": cli}), redirect_stderr(log):
            with self.assertRaises(RuntimeError), suite.run("run"):
                self.fail("resource refusal reached verification")
            result["reasons"][0]["code"] = raw
            with self.assertRaises(RuntimeError), suite.run("status"):
                self.fail("unknown refusal reached verification")
        self.assertNotIn(raw, log.getvalue())
        self.assertNotIn(raw, json.dumps(suite.report("all", {})))
        self.assertEqual(suite.rows["run"]["cause"], "RAM_HEADROOM")
        self.assertNotIn("cause", suite.rows["status"])
        self.assertEqual(suite.rows["run"]["status"], "FAIL")
        for key in ("stdout_sha256", "stderr_sha256"):
            self.assertEqual(len(suite.rows["run"][key]), 64)

    def test_diagnostic_receipt_and_system_exit_keep_failure(self):
        suite = Replay()
        cli = ModuleType("winding_field.cli")

        def abort(argv):
            raise SystemExit(2)

        cli.main = abort
        with (
            TemporaryDirectory() as tmp,
            patch.dict(sys.modules, {"winding_field.cli": cli}),
        ):
            path = Path(tmp) / "receipt.json"
            path.write_text(
                json.dumps({"error": "allocation under effective memory limits"})
            )
            with self.assertRaises(SystemExit), suite.run("run", diagnostic=path):
                self.fail("exit reached verification")
            self.assertEqual(suite.rows["run"]["cause"], "MEMORY_ADMISSION")
            self.assertEqual(suite.rows["run"]["exit_code"], 2)
            path.write_text("truncated")
            with self.assertRaises(SystemExit), suite.run("status", diagnostic=path):
                self.fail("exit reached verification")
            self.assertNotIn("cause", suite.rows["status"])

    def test_group_failure_leaves_dispatch_unexecuted(self):
        suite = Replay()

        def group(run, directory):
            raise ValueError(
                "historical Flatboi binary SHA256 mismatch or unavailable: /private"
            )

        with TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()) as error:
            suite.exercise(group, Path(tmp))
        report = suite.report("all", {})
        self.assertEqual(report["counts"]["NOT_RUN"], 59)
        self.assertFalse(report["profile_checks_passed"])
        self.assertEqual(suite.errors[0]["cause"], "FLATBOI_BINARY_PIN")
        self.assertNotIn("/private", error.getvalue())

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
        self.assertFalse(suite.report("cpu", blockers)["profile_checks_passed"])
        blockers["scroll surface"] = "missing pinned model"
        cpu = suite.report("cpu", blockers)
        self.assertEqual(cpu["extensions"][0]["status"], "BLOCKED")
        self.assertEqual(
            cpu["counts"], {"PASS": 55, "BLOCKED": 4, "FAIL": 0, "NOT_RUN": 0}
        )
        self.assertTrue(cpu["profile_checks_passed"])
        self.assertFalse(cpu["delivery_verified"])
        self.assertFalse(cpu["qualified"])
        self.assertFalse(suite.report("all", blockers)["profile_checks_passed"])
        suite.rows["run"].update(status="NOT_RUN")
        blockers["run"] = "missing input"
        self.assertFalse(suite.report("cpu", blockers)["profile_checks_passed"])
        suite.rows["run"].update(status="PASS")
        suite.rows["models"].update(status="FAIL")
        self.assertFalse(suite.report("cpu", blockers)["profile_checks_passed"])

    def test_extension_is_required_for_the_full_campaign(self):
        suite = Replay()
        for row in suite.rows.values():
            row.update(status="PASS")
        for state in ("NOT_RUN", "FAIL", "PASS"):
            suite.extension.update(status=state)
            result = suite.report("all", {})
            self.assertEqual(result["counts"]["PASS"], 59)
            self.assertEqual(result["extensions"][0]["status"], state)
            self.assertEqual(result["profile_checks_passed"], state == "PASS")
            self.assertFalse(result["delivery_verified"])
        suite.extension.update(status="FAIL")
        self.assertFalse(
            suite.report("cpu", {"scroll surface": "missing"})["profile_checks_passed"]
        )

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
                patch(
                    "tools.qualification.operation_science.installed",
                    side_effect=RuntimeError,
                ),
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
