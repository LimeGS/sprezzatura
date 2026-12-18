"""Installed SDK integration. Run in an isolated venv with native and SDK scripts on PATH."""

import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import sprezzatura as sp


class SDK(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.problem = self.root / "problem with spaces.rows"
        self.workspace = self.root / "native run"
        shutil.copyfile(fixtures / "coupled.rows", self.problem)
        self.session = sp.Session(self.problem, self.workspace, backend="cpu")

    def test_diagnose_cpu_without_scientific_runtime(self):
        check = subprocess.check_output(["sprezzatura-sdk", "doctor"], cwd=self.root)
        report = json.loads(check)
        self.assertEqual(report["binary_sha256"], self.session.binary_sha256)
        self.assertEqual(report["executable"], "PASS")
        self.assertEqual(report["shared_solver"], "NOT_RUN")
        for args in [
            ["--executable", str(self.root / "missing"), "doctor"],
            ["doctor", "--library", str(self.root / "missing")],
            ["--block-size", "1", "doctor"],
        ]:
            failure = subprocess.run(
                ["sprezzatura-sdk", *args],
                check=False,
                cwd=self.root,
                capture_output=True,
            )
            self.assertEqual(failure.returncode, 1)
            self.assertTrue(json.loads(failure.stdout)["error"])
        self.assertFalse(self.workspace.exists())

    def test_native_sdk_console(self):
        # Invoke the installed solver without an interpreter on the search path.
        binary = shutil.which("sprezzatura-native")
        prefix = [binary, "sdk", "--backend=cpu", "--block-size", "4"]
        env = {"PATH": "/nonexistent"}
        plan = json.loads(
            subprocess.check_output([*prefix, "plan", self.problem], env=env)
        )
        self.assertEqual(plan["blocks"], 3)
        args = [self.problem, self.workspace]
        solved = json.loads(
            subprocess.check_output([*prefix, "solve", *args, "1"], env=env)
        )
        verified = subprocess.run(
            [*prefix, "verify", *args], env=env, capture_output=True, check=False
        )
        self.assertEqual(verified.returncode, 2)
        self.assertEqual(json.loads(verified.stdout), solved)
        self.assertEqual(solved["binary_sha256"], self.session.binary_sha256)
        self.assertFalse(solved["converged"])
        self.assertNotIn("coarse_factor", solved)
        snapshot = json.loads(
            subprocess.check_output(
                ["sprezzatura-sdk", "--block-size=4", "snapshot", *args]
            )
        )
        self.assertEqual(
            snapshot,
            solved | {"generation_sha256": (self.workspace / "CURRENT").read_text()},
        )
        journal = self.session._journal
        journal.mkdir()
        (journal / "managed").touch()
        blocked = subprocess.run(
            [*prefix, "resume", *args, "1"], env=env, capture_output=True, check=False
        )
        self.assertEqual(blocked.returncode, 1)
        self.assertIn(b"managed session requires run_policy", blocked.stderr)
        self.assertEqual(
            snapshot["generation_sha256"], (self.workspace / "CURRENT").read_text()
        )

    def test_console_diagnostics_and_refusals(self):
        from sprezzatura.diagnostics import inventory

        def invoke(*args):
            return subprocess.run(
                ["sprezzatura-sdk", *args], capture_output=True, check=False
            )

        result = invoke("doctor", "--profile=ct", "--profile", "solver")
        self.assertEqual(result.returncode, 1)
        profiles = json.loads(result.stdout)["profiles"]
        self.assertEqual(profiles["ct"], inventory(["ct"])["ct"])
        self.assertEqual(profiles["solver"]["status"], "PASS")
        args = [self.problem, self.workspace, "--checkpoint-sha256", "0" * 64]
        for command in (
            ["rollback", *args],
            ["rollback", *args, "--run-sha256", "a" * 64, "--trust-legacy-report"],
            ["archive", *args],
            ["doctor", "--profile", "unknown"],
            ["plan", self.problem, "--spill-rows"],
        ):
            with self.subTest(command=command):
                invalid = invoke(*command)
                self.assertEqual(invalid.returncode, 2)
                self.assertIn(b"usage:", invalid.stderr)
                self.assertFalse(invalid.stdout)
        refused = invoke("migrate", "recipe", *args, "--target", "prepared")
        self.assertEqual(refused.returncode, 1)
        self.assertIn(b"Unsupported winding-block-solve-v1", refused.stderr)
        self.assertFalse(self.workspace.exists())

    def test_managed_console_rejects_workspace_aliases(self):
        session = sp.Session(self.problem, self.workspace, backend="cpu", block_size=4)
        session.run_policy(1, policy_sha256="8" * 64, decide=lambda event: False)
        current = self.workspace / "CURRENT"
        pointer = current.read_bytes()
        journal = session._journal
        history = {p.name: p.read_bytes() for p in journal.iterdir() if p.is_file()}
        for suffix in ("/.", "/././", "/../native run/.", "/"):
            with self.subTest(suffix=suffix):
                result = subprocess.run(
                    [
                        "sprezzatura-sdk",
                        "--block-size",
                        "4",
                        "resume",
                        self.problem,
                        str(self.workspace) + suffix,
                        "1",
                    ],
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(current.read_bytes(), pointer)
                self.assertEqual(
                    {p.name: p.read_bytes() for p in journal.iterdir() if p.is_file()},
                    history,
                )
                self.assertEqual(result.returncode, 1)
                self.assertIn(b"managed session requires run_policy", result.stderr)

    def test_console_requires_compatible_frontend(self):
        launcher = shutil.which("sprezzatura-sdk")
        env = dict(os.environ, PATH="/nonexistent")
        args = ["solve", self.problem, self.workspace, "1"]
        prepared = self.root / "prepared only"
        prepared.write_text(
            '#!/bin/sh\nif [ "$1" = sdk ]; then exit 1; fi\n'
            'exec sprezzatura-native "$@"\n'
        )
        prepared.chmod(0o700)
        for incompatible in ("/bin/true", prepared):
            failed = subprocess.run(
                [launcher, "--executable", incompatible, *args],
                env=env,
                capture_output=True,
                check=False,
            )
            self.assertEqual(failed.returncode, 1)
            self.assertFalse(failed.stdout)
            self.assertIn(b"SDK console", failed.stderr)
            self.assertFalse(self.workspace.exists())
        result = subprocess.check_output(
            [launcher, "--executable", shutil.which("sprezzatura-native"), *args],
            env=env,
        )
        self.assertEqual(
            json.loads(result)["binary_sha256"], self.session.binary_sha256
        )
        snapshot = subprocess.check_output(
            [
                launcher,
                "--executable",
                prepared,
                "snapshot",
                self.problem,
                self.workspace,
            ]
        )
        self.assertEqual(
            json.loads(snapshot)["binary_sha256"],
            hashlib.sha256(prepared.read_bytes()).hexdigest(),
        )

    def _substitute_console(self):
        child = self.root / "sprezzatura-native"
        child.write_text(
            '#!/bin/sh\nif [ "$2" = --version ]; then\n'
            "  echo sprezzatura-sdk-console-v1\n"
            "else\n"
            '  printf %s "$RESPONSE"\n'
            '  exit "$STATUS"\n'
            "fi\n"
        )
        child.chmod(0o700)
        return child

    def _substitute_response(self, child, args, output, status=0):
        return subprocess.run(
            [shutil.which("sprezzatura-sdk"), "--executable", child, *args],
            env=dict(
                os.environ, PATH="/nonexistent", RESPONSE=output, STATUS=str(status)
            ),
            capture_output=True,
            check=False,
        )

    def test_console_requires_action_receipt_after_version(self):
        child = self._substitute_console()
        solve = ["solve", self.problem, self.workspace, "1"]
        plan = json.dumps(asdict(self.session.plan))
        valid = asdict(
            sp.Session(self.problem, self.root / "ref", backend="cpu").solve(1)
        )
        valid["binary_sha256"] = hashlib.sha256(child.read_bytes()).hexdigest()
        for args, output in (
            (solve, ""),
            (solve, "not JSON"),
            (solve, "{}"),
            (solve, plan),
            (solve, json.dumps(valid | {"field": [0]})),
            (solve, json.dumps(valid | {"binary_sha256": "0" * 64})),
            (solve, '{"nodes":1,' + json.dumps(valid)[1:]),
            (["snapshot", self.problem, self.workspace], json.dumps(valid)),
            (["verify", self.problem, self.workspace], json.dumps(valid)),
            (["plan", self.problem], "[]"),
            (["doctor"], '{"executable":"PASS"}'),
        ):
            with self.subTest(command=args[0], output=output):
                result = self._substitute_response(child, args, output)
                self.assertEqual(result.returncode, 1)
                if args[0] == "doctor":
                    self.assertIn("receipt", json.loads(result.stdout)["error"])
                else:
                    self.assertFalse(result.stdout)
                    self.assertIn(b"receipt", result.stderr)
        self.assertFalse(self.workspace.exists())

    def test_console_checks_submitted_problem(self):
        child = self._substitute_console()
        ramp = fixtures / "ramp.rows"
        plan = asdict(sp.inspect(ramp, backend="cpu", amg=True))
        equivalent = self.root / "same rows"
        equivalent.write_bytes(b"\t" + ramp.read_bytes().replace(b"1.25", b"125e-2"))
        changed = self.root / "changed rows"
        changed.write_bytes(ramp.read_bytes().replace(b"1.25", b"1.5"))
        for problem, change, status in (
            (ramp, {}, 0),
            (equivalent, {}, 0),
            (self.problem, {}, 1),
            (changed, {}, 1),
            (ramp, {"nodes": 13}, 1),
            (ramp, {"rows": 23}, 1),
            (ramp, {"problem_sha256": self.session.plan.problem_sha256}, 1),
        ):
            with self.subTest(problem=problem, change=change):
                output = json.dumps(plan | change)
                result = self._substitute_response(
                    child, ["--amg", "plan", problem], output
                )
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertEqual(result.stdout, b"" if status else output.encode())

    def test_console_checks_rows_even_with_matching_digest(self):
        child = self._substitute_console()
        for row, status in (
            ("1 0 2 1 -1 0 1", 0),
            ("0 0 1 1 1", 1),
            ("-1 0 1 1 1", 1),
            ("1 0 2 1 1 2 1", 1),
            ("1 0 2 1 1 0 0", 1),
            ("1 0 2 1 1 0 -0", 1),
            ("1 0 2 1 1 1 -1", 1),
            ("1 0 1 0 1", 1),
        ):
            with self.subTest(row=row):
                # Canonical spelling lets the substitute hash even an invalid row.
                raw = f"WFROWS1 1 1 2 1 2\n0 1\n1 0 1 0 1\n{row}\n".encode()
                self.problem.write_bytes(raw)
                plan = asdict(self.session.plan) | {
                    "nodes": 2,
                    "rows": 2,
                    "problem_sha256": hashlib.sha256(raw).hexdigest(),
                }
                args = ["plan", self.problem]
                native = subprocess.run(
                    ["sprezzatura-native", *args], capture_output=True, check=False
                )
                self.assertEqual(native.returncode, status, native.stderr)
                if not status:
                    self.assertEqual(json.loads(native.stdout), plan)
                output = json.dumps(plan)
                result = self._substitute_response(child, args, output)
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertEqual(result.stdout, b"" if status else output.encode())

    def test_console_checks_submitted_problem_on_incomplete_verify(self):
        child = self._substitute_console()
        report = asdict(self.session.solve(1))
        report["binary_sha256"] = hashlib.sha256(child.read_bytes()).hexdigest()
        output = json.dumps(report)
        args = ["verify", self.problem, self.workspace]
        rows = self.problem.read_bytes()
        self.problem.write_bytes(rows.replace(b"0 1.25\n11 -1.75", b"11 -1.75\n0 1.25"))
        matching = self._substitute_response(child, args, output, status=2)
        self.assertEqual(matching.returncode, 2, matching.stderr)
        self.assertEqual(matching.stdout, output.encode())
        self.problem.write_bytes(rows.replace(b"1.5 0.5", b"1.5 0.25"))
        swapped = self._substitute_response(child, args, output, status=2)
        self.assertEqual(swapped.returncode, 1)
        self.assertFalse(swapped.stdout)

    def test_native_console_checks_selected_problem_before_solve(self):
        selected = self.root / "selected"
        invoked = self.root / "solve invoked"
        ramp = fixtures / "ramp.rows"
        plan = json.dumps(asdict(sp.inspect(ramp, backend="cpu")))
        selected.write_text(
            f"#!/bin/sh\nif [ \"$1\" = inspect ]; then echo '{plan}'; exit 0; fi\n"
            f"touch '{invoked}'\nexit 1\n"
        )
        selected.chmod(0o700)
        prefix = ["sprezzatura-native", "sdk", "--executable", selected]
        matching = subprocess.check_output([*prefix, "inspect", ramp])
        self.assertEqual(json.loads(matching), json.loads(plan))
        for args in (
            ["inspect", self.problem],
            ["solve", self.problem, self.workspace, "1"],
        ):
            with self.subTest(args=args):
                result = subprocess.run(
                    [*prefix, *args], capture_output=True, check=False
                )
                self.assertFalse(invoked.exists())
                self.assertEqual(result.returncode, 1)
                self.assertFalse(result.stdout)
                self.assertFalse(self.workspace.exists())

    def test_console_checks_syntax_before_controls(self):
        for args, status in (
            (["--workers", "0", "plan"], 2),
            (["--workers", "0", "plan", self.problem], 1),
            (["--amg", "--spill-rows", "solve", self.problem], 2),
            (["--workers", "0", "resume", self.problem, self.workspace, "bad"], 2),
        ):
            with self.subTest(args=args):
                result = subprocess.run(
                    ["sprezzatura-sdk", *args], capture_output=True, check=False
                )
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertFalse(result.stdout)
                if status == 2:
                    self.assertIn(b"usage:", result.stderr)
                else:
                    self.assertIn(b"incompatible engine or problem", result.stderr)

    def test_console_preserves_end_of_options(self):
        shutil.copyfile(self.problem, self.root / "--help")
        for args, status in (
            (["--", "verify", "--help"], 2),
            (["verify", "--", "--help"], 2),
            (["--", "doctor", "--help"], 2),
            (["--", "doctor"], 0),
            (["doctor", "--"], 0),
            (["--", "plan", "--help"], 0),
            (["plan", "--", "--help"], 0),
            (["verify", "--help"], 0),
        ):
            with self.subTest(args=args):
                native, installed = (
                    subprocess.run(
                        [*prefix, *args],
                        cwd=self.root,
                        capture_output=True,
                        check=False,
                    )
                    for prefix in (["sprezzatura-native", "sdk"], ["sprezzatura-sdk"])
                )
                self.assertEqual(native.returncode, status, native.stderr)
                self.assertEqual(installed.returncode, status, installed.stderr)
                self.assertEqual(installed.stdout, native.stdout)
                if status:
                    self.assertIn(b"usage:", installed.stderr)
                    if "verify" in args:
                        self.assertIn(b"required: workspace", installed.stderr)

    def test_console_enforces_requested_storage_mode(self):
        child = self._substitute_console()
        ramp = fixtures / "ramp.rows"
        amg = asdict(sp.inspect(ramp, backend="cpu", amg=True))
        limit = asdict(self.session.plan)
        for flags, plan, status in (
            (["--amg"], amg, 0),
            (["--amg", "--spill-rows"], amg, 1),
            (["--amg", "--block-size", "2"], amg, 1),
            (["--amg", "--coarse-factor", "2"], amg, 1),
            (["--amg", "--workers", "1"], amg, 2),
            (["--workers", "2"], limit, 1),
            (["--workers", "0"], limit, 1),
            ([], limit, 0),
            (["--spill-rows"], limit | {"nodes": 16777217}, 1),
        ):
            with self.subTest(flags=flags, nodes=plan["nodes"], rows=plan["rows"]):
                problem = ramp if "--amg" in flags else self.problem
                result = self._substitute_response(
                    child, [*flags, "plan", problem], json.dumps(plan)
                )
                self.assertEqual(result.returncode, status, result.stderr)
                if status:
                    self.assertFalse(result.stdout)
                    self.assertTrue(result.stderr)
                else:
                    self.assertEqual(json.loads(result.stdout), plan)

    def test_console_storage_limits_with_matching_inputs(self):
        child = self._substitute_console()
        for nodes, rows in ((65536, 131072), (65537, 0), (1, 131073)):
            self.problem.write_text(
                f"WFROWS1 1 1 {nodes} {nodes} {rows}\n"
                + "".join(f"{i} 1\n" for i in reversed(range(nodes)))
                + "1 1 1 0 1\n" * rows
            )
            plan = sp.inspect(self.problem, backend="cpu", spill_rows=True)
            output = json.dumps(asdict(plan))
            for flags in ([], ["--spill-rows"]):
                with self.subTest(flags=flags, nodes=nodes, rows=rows):
                    result = self._substitute_response(
                        child, [*flags, "inspect", self.problem], output
                    )
                    allowed = flags or (nodes <= 65536 and rows <= 131072)
                    self.assertEqual(result.returncode, 0 if allowed else 1)
                    self.assertEqual(result.stdout, output.encode() if allowed else b"")

    def test_console_checks_entire_doctor_json(self):
        child = self._substitute_console()
        solver = {
            "status": "PASS",
            "backend": "cpu",
            "precision": "float64",
            "binary_sha256": hashlib.sha256(child.read_bytes()).hexdigest(),
            "executable": "PASS",
            "shared_solver": "NOT_RUN",
        }
        args = ["doctor", "--profile", "solver"]
        valid = json.dumps({"profiles": {"solver": solver}})
        result = self._substitute_response(child, args, valid)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, valid.encode())
        for fragment in (
            "NaN",
            "Infinity",
            "-Infinity",
            '[{"nested":NaN}]',
            '{"nested":[1e999]}',
            '{"a":1,"a":2}',
            r'[{"a":1,"\u0061":2}]',
        ):
            with self.subTest(fragment=fragment):
                output = valid[:-1] + ',"extra":' + fragment + "}"
                result = self._substitute_response(child, args, output)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(set(json.loads(result.stdout)), {"error"})
        for output in ('{"error":NaN}', '{"error":"bad","error":"other"}'):
            failed = self._substitute_response(child, args, output, status=1)
            self.assertEqual(failed.returncode, 1)
            self.assertIn("receipt", json.loads(failed.stdout)["error"])

    def test_console_preserves_text_actions(self):
        for args in (
            ["--version"],
            ["--help"],
            ["solve", "-h"],
            ["doctor", "--help"],
            ["--amg", "--spill-rows", "plan", "--help"],
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    subprocess.check_output(["sprezzatura-sdk", *args]),
                    subprocess.check_output(["sprezzatura-native", "sdk", *args]),
                )

    def test_console_never_accepts_child_checkpoint_requests(self):
        from sprezzatura import cli, migration

        child = self.root / "sprezzatura-native"
        invoked = self.root / "invoked"
        request = {
            "method": "archive",
            "source": "unrelated",
            "destination": "unrequested",
            "pins": {"checkpoint_sha256": "a" * 64, "run_sha256": "b" * 64},
        }
        child.write_text(
            f"#!{sys.executable}\nimport os, sys\n"
            "if sys.argv[1:] == ['sdk', '--version']:\n"
            "    print('sprezzatura-sdk-console-v1')\n"
            "    sys.exit(0)\n"
            f"open({str(invoked)!r}, 'w').close()\n"
            "if 'SPREZZATURA_CONSOLE_FD' in os.environ:\n"
            "    fd = int(os.environ['SPREZZATURA_CONSOLE_FD'])\n"
            f"    os.write(fd, {json.dumps(request).encode()!r} + b'\\n')\n"
            "    os.read(fd, 4096)\n"
            "sys.exit(1)\n"
        )
        child.chmod(0o700)
        with (
            patch.dict(os.environ, PATH=str(self.root)),
            patch.object(sys, "argv", ["sprezzatura-sdk", "plan", str(self.problem)]),
            patch.object(migration, "archive", return_value={}) as archive,
            patch.object(migration, "rollback", return_value={}) as rollback,
        ):
            status = cli.main()
            self.assertTrue(invoked.exists())
            archive.assert_not_called()
            rollback.assert_not_called()
            self.assertEqual(status, 1)

    def test_console_checks_selected_executable_receipts(self):
        selected = self.root / "test solver"
        plan = json.dumps(asdict(self.session.plan))
        result = asdict(self.session.solve(1))
        before = (self.workspace / "CURRENT").read_bytes()
        for change in ({"field": [0]}, {"problem_sha256": "0" * 64}, {"energy": -1}):
            receipt = json.dumps(result | change)
            selected.write_text(
                f"#!/bin/sh\nif [ \"$1\" = inspect ]; then echo '{plan}'; exit 0; fi\n"
                f"echo '{receipt}'\nexit 2\n"
            )
            selected.chmod(0o700)
            invalid = subprocess.run(
                [
                    "sprezzatura-sdk",
                    "--executable",
                    selected,
                    "verify",
                    self.problem,
                    self.workspace,
                ],
                check=False,
                capture_output=True,
            )
            self.assertEqual(invalid.returncode, 1)
            self.assertTrue(invalid.stderr)
            self.assertFalse(invalid.stdout)
        self.assertEqual((self.workspace / "CURRENT").read_bytes(), before)

    def test_console_compares_tolerance_as_binary64(self):
        selected = self.root / "test solver"
        plan = json.dumps(asdict(self.session.plan))
        result = json.dumps(asdict(self.session.solve(1)))
        for spelling, status in (
            ("9.9999999999999998e-13", 2),
            ("1.0000000000000002e-12", 1),
        ):
            with self.subTest(spelling=spelling):
                receipt = result.replace('"rtol": 1e-12', f'"rtol": {spelling}')
                self.assertNotEqual(receipt, result)
                selected.write_text(
                    f"#!/bin/sh\nif [ \"$1\" = inspect ]; then echo '{plan}'; exit 0; fi\n"
                    f"echo '{receipt}'\nexit 2\n"
                )
                selected.chmod(0o700)
                proc = subprocess.run(
                    [
                        "sprezzatura-sdk",
                        "--executable",
                        selected,
                        "verify",
                        self.problem,
                        self.workspace,
                    ],
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, status, proc.stderr)
                if status == 2:
                    self.assertEqual(json.loads(proc.stdout)["rtol"], 1e-12)
                else:
                    self.assertIn(b"receipt differs from plan", proc.stderr)

    def test_doctor_compares_tolerance_as_binary64(self):
        self.problem.write_text("WFROWS1 1 1 2 1 1\n0 1\n1 2 2 0 -1 1 1\n")
        probe = sp.Session(self.problem, self.workspace, backend="cpu")
        plan = json.dumps(asdict(probe.plan))
        solved = json.dumps(asdict(probe.solve(1)))
        selected = self.root / "test solver"
        for spelling, status in (
            ("9.9999999999999998e-13", 0),
            (str(math.nextafter(1e-12, math.inf)), 1),
        ):
            with self.subTest(spelling=spelling):
                verified = solved.replace('"rtol": 1e-12', f'"rtol": {spelling}')
                self.assertNotEqual(verified, solved)
                selected.write_text(
                    '#!/bin/sh\ncase "$1" in\n'
                    f"inspect) echo '{plan}';;\n"
                    f"solve) echo '{solved}';;\n"
                    f"verify) echo '{verified}';;\n"
                    "*) exit 1;;\nesac\n"
                )
                selected.chmod(0o700)
                result = subprocess.run(
                    ["sprezzatura-sdk", "--executable", selected, "doctor"],
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(result.returncode, status, result.stdout)
                report = json.loads(result.stdout)
                if status:
                    self.assertIn("receipt differs from plan", report["error"])
                else:
                    self.assertEqual(report["executable"], "PASS")

    def test_parent_alias_is_bound_before_reserving_a_workspace(self):
        directory = self.root / "parent"
        directory.mkdir()
        alias = self.root / "alias"
        alias.symlink_to(directory, target_is_directory=True)
        session = sp.Session(self.problem, alias / "run", backend="cpu")
        alias.unlink()
        alias.symlink_to(self.root, target_is_directory=True)
        first = session.solve(1)
        self.assertTrue((directory / "run" / "CURRENT").exists())
        self.assertFalse((self.root / "run").exists())
        self.assertEqual(session.verify(), first)

    def test_minimal(self):
        for package in ("torch", "scipy", "numpy", "numba", "fastapi"):
            self.assertIsNone(importlib.util.find_spec(package))
        self.assertEqual(self.session.plan.nodes, 12)
        self.assertFalse(self.workspace.exists())
        with self.assertRaisesRegex(ValueError, "cpu"):
            sp.inspect(self.problem, backend="cuda")
        with self.assertRaisesRegex(sp.EngineError, "install"):
            sp.inspect(self.problem, backend="cpu", executable=self.root / "absent")

    def test_amg_plan_and_resume(self):
        chain = self.root / "chain.rows"
        n = 128
        chain.write_text(
            f"WFROWS1 1 1 {n} 1 {n - 1}\n0 1\n"
            + "".join(f"{1 + i % 3} 0.25 2 {i} -1 {i + 1} 1\n" for i in range(n - 1))
        )
        run = sp.Session(chain, self.workspace, backend="cpu", amg=True)
        self.assertIsInstance(run.plan, sp.AMGPlan)
        self.assertGreater(run.plan.amg_levels, 1)
        paused = run.solve(0)
        self.assertFalse(paused.converged)
        self.assertEqual(run.verify(), paused)
        with self.assertRaises(sp.EngineError):
            sp.Session(chain, self.workspace, backend="cpu").resume(1)
        result = json.loads(
            subprocess.check_output(
                ["sprezzatura-sdk", "--amg", "resume-to", chain, self.workspace, "150"]
            )
        )
        self.assertEqual(result["method"], "amg-pcg")
        self.assertEqual(result["amg_levels"], run.plan.amg_levels)
        self.assertTrue(result["converged"])
        snap = run.snapshot()
        self.assertIsInstance(snap, sp.AMGSnapshot)
        self.assertEqual(list(snap.field), result["field"])
        self.assertLess(
            max(abs(x - (1 + i / 4)) for i, x in enumerate(snap.field)), 1e-8
        )

    def test_unsupported_amg_never_falls_back(self):
        for flags in (["--amg", "--amg"], ["--amg", "--workers", "1"]):
            proc = subprocess.run(
                ["sprezzatura-sdk", *flags, "plan", self.problem],
                check=False,
                capture_output=True,
            )
            self.assertEqual(proc.returncode, 2)
        with self.assertRaisesRegex(ValueError, "hierarchy depth"):
            sp.AMGPlan(
                **(
                    asdict(self.session.plan)
                    | {"method": "amg-pcg", "nodes": 1, "rows": 1, "amg_levels": 12}
                )
            )
        for kw in ({"spill_rows": True}, {"block_size": 4}):
            with self.assertRaises(sp.EngineError):
                sp.inspect(self.problem, backend="cpu", amg=True, **kw)
        with (
            patch("sprezzatura._call", return_value=asdict(self.session.plan)),
            self.assertRaises(sp.EngineError),
        ):
            sp.inspect(self.problem, backend="cpu", amg=True)
        for level in [None, 0, True, 13]:
            with self.assertRaises(ValueError):
                sp.AMGPlan(
                    **(
                        asdict(self.session.plan)
                        | {"method": "amg-pcg", "amg_levels": level}
                    )
                )

    def test_resume_and_cli(self):
        partial = self.session.solve(1)
        self.assertFalse(partial.converged)
        self.assertEqual(self.session.verify(), partial)
        proc = subprocess.run(
            ["sprezzatura-sdk", "verify", self.problem, self.workspace],
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertFalse(json.loads(proc.stdout)["converged"])
        resumed = json.loads(
            subprocess.check_output(
                ["sprezzatura-sdk", "resume", self.problem, self.workspace, "99"]
            )
        )
        self.assertTrue(resumed["converged"])
        self.assertEqual(resumed["binary_sha256"], self.session.binary_sha256)
        checked = self.session.verify()
        self.assertEqual(tuple(resumed["field"]), checked.field)
        self.assertEqual(checked, self.session.resume(0))
        direct = json.loads(
            subprocess.check_output(
                [
                    "sprezzatura-native",
                    "solve",
                    self.problem,
                    self.root / "direct",
                    "100",
                ]
            )
        )
        self.assertEqual(tuple(direct["field"]), checked.field)
        self.assertEqual(direct["iterations"], checked.iterations)
        self.assertEqual(
            (self.root / "direct" / "CURRENT").read_bytes(),
            (self.workspace / "CURRENT").read_bytes(),
        )

    def test_observation_conversion(self):
        manifest = json.loads((fixtures / "coupled.json").read_bytes())
        data = [list(manifest["gradient_xyz_turns_per_um"]) for _ in range(12)]
        inputs = {
            "gradients_xyz": data,
            "weights": [
                1 + x + 2 * y + z for z in range(2) for y in range(2) for x in range(3)
            ],
            "shape_zyx": (2, 2, 3),
            "spacing_xyz_um": (2, 3, 5),
            "anchors": manifest["anchors"],
            "pairs": [(i, j, 2.5) for i, j in manifest["pairs"]],
        }
        problem = sp.FieldProblem.from_observations(**inputs)
        data[0][0] = 5000
        path = problem.write(self.root / "converted.rows")
        self.assertEqual(sp.inspect(path, backend="cpu"), self.session.plan)
        with self.assertRaises(FileExistsError):
            problem.write(path)
        for change in (
            {"anchors": []},
            {"anchors": [(0, 10**500)]},
            {"anchors": [(0, 0), (0, 1)]},
            {"weights": [0] * 12},
            {"pairs": [(0, 12, 1)]},
            {"spacing_xyz_um": (1, 2, float("nan"))},
        ):
            with self.assertRaises(ValueError):
                sp.FieldProblem.from_observations(**(inputs | change))
        edge = sp.FieldProblem.from_observations(
            [(1, 0, 0), (3, 0, 0)],
            [2, 4],
            shape_zyx=(1, 1, 2),
            spacing_xyz_um=(3, 1, 1),
            anchors=[(0, 2)],
        )
        run = sp.Session(
            edge.write(self.root / "edge.rows"), self.workspace, backend="cpu"
        )
        self.assertEqual(run.solve(1).field, (2, 8))

    def test_grid_budget_before_sample_conversion(self):
        from sprezzatura.problem import _grid_budget

        class Samples:
            def __iter__(self):
                raise AssertionError("read samples before grid admission")

            def __len__(self):
                return 65538

        shape = (32, 32, 64)
        with self.assertRaisesRegex(ValueError, "191488 > 131072"):
            sp.FieldProblem.from_observations(
                Samples(),
                (),
                shape_zyx=shape,
                spacing_xyz_um=(1, 1, 1),
                anchors=[(0, 0)],
            )
        with self.assertRaisesRegex(ValueError, "prepared row limit exceeded"):
            sp.FieldProblem.from_observations(
                Samples(),
                (),
                shape_zyx=(1, 1, 65536),
                spacing_xyz_um=(1, 1, 1),
                anchors=[(0, 0)],
                pairs=Samples(),
            )
        self.assertEqual(_grid_budget(shape, True), (191488, 67_108_864 - 191488))
        self.assertEqual(_grid_budget((1, 1, 65536), False), (65535, 65537))
        self.assertEqual(
            _grid_budget((1, 1, 524288), True), (524287, 67_108_864 - 524287)
        )
        self.assertEqual(_grid_budget((256, 256, 256), True), (50_135_040, 16_973_824))
        with self.assertRaisesRegex(ValueError, "16777217 > 16777216"):
            _grid_budget((1, 1, 16_777_217), True)

    def test_reject_underflow_before_publication(self):
        path = self.root / "invalid.rows"
        for gradient, spacing in [(1e-200, 1e-200), (1e-200, 1e-110), (5e-324, 1)]:
            with (
                self.subTest(gradient=gradient, spacing=spacing),
                self.assertRaises(ValueError),
            ):
                sp.FieldProblem.from_observations(
                    [(gradient, 0, 0)] * 2,
                    [1, 1],
                    shape_zyx=(1, 1, 2),
                    spacing_xyz_um=(spacing, 1, 1),
                    anchors=[(0, 0)],
                ).write(path)
            self.assertFalse(path.exists())

    def test_preserve_cancellation_boundary(self):
        x = sys.float_info.min

        def edge(y):
            return sp.FieldProblem.from_observations(
                [(x, 0, 0), (y, 0, 0)],
                [1, 1],
                shape_zyx=(1, 1, 2),
                spacing_xyz_um=(2**54, 1, 1),
                anchors=[(0, 0)],
            ).prepared()

        with self.assertRaises(ValueError):
            edge(-math.nextafter(x, math.inf))
        self.assertIn(b"1 0 2 0 -1 1 1", edge(-x))

    def test_schwarz_persistence(self):
        session = sp.Session(self.problem, self.workspace, backend="cpu", block_size=4)
        self.assertEqual(session.plan.blocks, 3)
        partial = session.solve(2)
        self.assertFalse(partial.converged)
        self.assertEqual(session.verify(), partial)
        pointer = (self.workspace / "CURRENT").read_bytes()
        with self.assertRaises(sp.EngineError):
            self.session.resume(1)
        with self.assertRaises(sp.EngineError):
            sp.Session(
                self.problem, self.workspace, backend="cpu", block_size=5
            ).resume(1)
        self.assertEqual(pointer, (self.workspace / "CURRENT").read_bytes())
        resumed = json.loads(
            subprocess.check_output(
                [
                    "sprezzatura-sdk",
                    "--workers",
                    "3",
                    "--spill-rows",
                    "--block-size",
                    "4",
                    "resume",
                    self.problem,
                    self.workspace,
                    "126",
                ]
            )
        )
        verified = session.verify()
        self.assertTrue(verified.converged)
        self.assertEqual(verified.method, "multiplicative-schwarz")
        self.assertEqual(verified.field, tuple(resumed["field"]))
        self.assertEqual(verified.iterations, resumed["iterations"])
        direct = sp.Session(
            self.problem, self.root / "continuous", backend="cpu", block_size=4
        )
        self.assertEqual(direct.solve(128), verified)
        self.assertEqual(
            (self.root / "continuous" / "CURRENT").read_bytes(),
            (self.workspace / "CURRENT").read_bytes(),
        )

    def test_oversized_sparse_row_and_hash_boundary(self):
        n = 1100
        path = self.root / "wide.rows"
        row = "1 1 1100 " + " ".join(f"{i} 1" for i in range(n))
        path.write_text(f"WFROWS1 1 1 {n} 0 2\n{row}\n{row}\n")
        spilled = sp.Session(path, self.workspace, backend="cpu", spill_rows=True)
        expected = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(spilled.plan.problem_sha256, expected)
        self.assertEqual(spilled.plan, sp.inspect(path, backend="cpu"))
        self.assertEqual(
            spilled.solve(1).field,
            sp.Session(path, self.root / "resident", backend="cpu").solve(1).field,
        )

    def test_snapshot_and_absolute_budget(self):
        for width in (None, 4):
            run = self.root / f"locked-{width}"
            session = sp.Session(self.problem, run, backend="cpu", block_size=width)
            session.solve(1)
            snap = session.snapshot()
            self.assertEqual(snap.iterations, 1)
            self.assertEqual(snap.generation_sha256, (run / "CURRENT").read_text())
            self.assertEqual(snap.field, session.verify().field)
            with self.assertRaises(sp.EngineError):
                session.extend_budget(0)
            self.assertEqual(session.snapshot(), snap)
            advanced = session.extend_budget(2)
            self.assertEqual(advanced.iterations, 2)
            self.assertEqual(session.extend_budget(2), advanced)

    def test_coarse_cli(self):
        prefix = ["sprezzatura-sdk", "--block-size", "4"]
        command = ["inspect", self.problem]
        factor = ["--coarse-factor", "2"]
        legacy = json.loads(subprocess.check_output(prefix + command))
        self.assertNotIn("coarse_factor", legacy)
        current = json.loads(subprocess.check_output(prefix + factor + command))
        self.assertEqual(current, legacy | {"coarse_factor": 2})
        repeated = subprocess.run(
            prefix + factor + factor + command, check=False, capture_output=True
        )
        self.assertEqual(repeated.returncode, 2)
        self.assertIn(b"duplicate --coarse-factor", repeated.stderr)

    def test_coarse_resume(self):
        def session(factor, **kwargs):
            return sp.Session(
                self.problem,
                self.workspace,
                backend="cpu",
                block_size=4,
                coarse_factor=factor,
                **kwargs,
            )

        first = session(2).solve(1)
        self.assertEqual(first.coarse_factor, 2)
        self.assertLess(first.energy, self.session_energy())
        pointer = (self.workspace / "CURRENT").read_text()
        self.assertTrue(
            (self.workspace / pointer).read_bytes().startswith(b"WFSCHWARZ2 4 2 ")
        )
        for factor in (None, 3):
            with self.assertRaises(sp.EngineError):
                session(factor).resume(1)
            self.assertEqual((self.workspace / "CURRENT").read_text(), pointer)
        resumed = session(2, workers=3, spill_rows=True).extend_budget(100)
        self.assertTrue(resumed.converged)
        self.assertEqual(session(2).snapshot().coarse_factor, 2)
        other = sp.Session(
            self.problem,
            self.root / "whole",
            backend="cpu",
            block_size=4,
            coarse_factor=2,
        )
        self.assertEqual(resumed, other.solve(100))
        with self.assertRaises(sp.EngineError):
            sp.inspect(self.problem, backend="cpu", coarse_factor=2)
        for factor in (True, 1, 0, 65537, 2.0):
            with self.assertRaises(sp.EngineError):
                session(factor)

    def session_energy(self):
        return (
            sp.Session(self.problem, self.root / "zero", backend="cpu", block_size=4)
            .solve(0)
            .energy
        )

    def test_reject_inconsistent_schwarz_vectors(self):
        session = sp.Session(self.problem, self.workspace, backend="cpu", block_size=4)
        session.solve(1)
        pointer = self.workspace / "CURRENT"
        original = (self.workspace / pointer.read_text()).read_bytes()
        for index in (2, 3):
            lines = original.splitlines(keepends=True)
            lines[index] = b"0 " * 12 + b"\n"
            modified = b"".join(lines)
            digest = hashlib.sha256(modified).hexdigest()
            (self.workspace / digest).write_bytes(modified)
            pointer.write_text(digest)
            with self.assertRaisesRegex(sp.EngineError, "mismatch"):
                session.snapshot()
            with self.assertRaisesRegex(sp.EngineError, "mismatch"):
                session.resume(1)
            self.assertEqual(pointer.read_text(), digest)

    def test_stop_at_committed_sweep(self):
        n = 2048
        source = self.root / "chain.rows"
        source.write_text(
            f"WFROWS1 1 1 {n} 1 {n - 1}\n0 0\n"
            + "".join(f"1 1 2 {i} -1 {i + 1} 1\n" for i in range(n - 1))
        )
        with subprocess.Popen(
            [
                "sprezzatura-native",
                "--block-size",
                "1",
                "--events",
                "solve",
                source,
                self.workspace,
                "256",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        ) as child:
            first = child.stderr.readline()
            child.terminate()
            output, tail = child.communicate()
            events = [json.loads(line) for line in (first + tail).splitlines()]
            report = json.loads(output)
            self.assertEqual(child.returncode, 143)
        session = sp.Session(source, self.workspace, backend="cpu", block_size=1)
        snap = session.snapshot()
        self.assertFalse(snap.converged)
        self.assertEqual(snap.iterations, len(events))
        self.assertEqual(list(snap.field), report["field"])
        for k, event in enumerate(events, 1):
            self.assertEqual(event["event"], "SweepCommitted")
            self.assertEqual(event["iterations"], k)
            self.assertEqual(event["problem_sha256"], snap.problem_sha256)
            path = self.workspace / event["generation_sha256"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), path.name)
        self.assertEqual(events[-1]["generation_sha256"], snap.generation_sha256)
        resumed = session.extend_budget(snap.iterations + 1)
        whole = sp.Session(source, self.root / "whole", backend="cpu", block_size=1)
        self.assertEqual(resumed, whole.solve(snap.iterations + 1))

    def test_managed_policy_never_adopts_a_foreign_directory(self):
        session = sp.Session(self.problem, self.workspace, backend="cpu", block_size=4)
        other = session._journal
        other.mkdir()
        (other / "CURRENT").write_text("foreign")
        with self.assertRaisesRegex(sp.EngineError, "journal"):
            session.run_policy(0, policy_sha256="b" * 64, decide=lambda event: False)
        self.assertEqual(list(other.iterdir()), [other / "CURRENT"])
        self.assertFalse(self.workspace.exists())
        self.assertEqual(session.solve(0).iterations, 0)

    def test_managed_interrupted_bootstrap_before_current(self):
        session = sp.Session(self.problem, self.workspace, backend="cpu", block_size=4)
        seen = []

        def run():
            return session.run_policy(
                1,
                policy_sha256="2" * 64,
                decide=lambda event: seen.append(event.snapshot.iterations) or False,
            )

        def interrupt(seed, action, *args):
            self.assertEqual((action, args), ("solve", ("0",)))
            seed._workspace.mkdir()
            (seed._workspace / ".stage").write_bytes(b"torn")
            raise InterruptedError

        with (
            patch.object(sp.Session, "_execute", interrupt),
            self.assertRaises(InterruptedError),
        ):
            run()
        self.assertFalse(self.workspace.exists())
        self.assertFalse(session._journal.exists())
        self.assertEqual(run().snapshot.iterations, 1)
        self.assertEqual(seen, [0, 1])

    def test_competing_initial_consumer_keeps_winning_policy(self):
        from sprezzatura import sweeps

        session = sp.Session(self.problem, self.workspace, backend="cpu", block_size=4)
        publish = sweeps._publish
        decisions = []

        def run(digest):
            return session.run_policy(
                1,
                policy_sha256=digest,
                decide=lambda e: decisions.append(e.policy_sha256) or False,
            )

        def compete(source, target, **kwargs):
            if target == session._journal:
                with patch.object(sweeps, "_publish", publish):
                    run("9" * 64)
            publish(source, target, **kwargs)

        with (
            patch.object(sweeps, "_publish", compete),
            self.assertRaisesRegex(sp.EngineError, "already exists"),
        ):
            run("8" * 64)
        self.assertEqual(run("9" * 64).snapshot.iterations, 1)
        self.assertEqual(decisions, ["9" * 64, "9" * 64])

    def test_plain_solve_wins_before_journal_publication(self):
        from sprezzatura import sweeps

        session = sp.Session(self.problem, self.workspace, backend="cpu", block_size=4)
        publish = sweeps._publish

        def interleave(source, target, **kwargs):
            if target == session._journal:
                self.assertEqual(session.solve(1).iterations, 1)
            publish(source, target, **kwargs)

        with (
            patch.object(sweeps, "_publish", interleave),
            self.assertRaisesRegex(sp.EngineError, "existing workspace"),
        ):
            session.run_policy(1, policy_sha256="a" * 64, decide=lambda event: False)
        self.assertFalse(session._journal.exists())
        self.assertEqual(session.resume(1).iterations, 2)

    def test_journal_wins_before_plain_solve(self):
        from sprezzatura import sweeps

        session = sp.Session(self.problem, self.workspace, backend="cpu", block_size=4)
        publish = sweeps._publish

        def interleave(source, target, **kwargs):
            publish(source, target, **kwargs)
            if target == session._journal:
                with self.assertRaisesRegex(sp.EngineError, "managed session"):
                    session.solve(1)
                self.assertFalse(self.workspace.exists())

        with patch.object(sweeps, "_publish", interleave):
            result = session.run_policy(
                1, policy_sha256="a" * 64, decide=lambda event: False
            )
        self.assertEqual(result.snapshot, session.snapshot())
        self.assertEqual(result.snapshot.iterations, 1)

    def test_plain_solve_excludes_policy_through_native_creation(self):
        session = sp.Session(self.problem, self.workspace, backend="cpu", block_size=4)
        execute = session._execute

        def interleave(action, *args, **kwargs):
            if action == "solve":
                self.assertEqual(len(kwargs["pass_fds"]), 1)
                with self.assertRaisesRegex(sp.EngineError, "active"):
                    session.run_policy(
                        1, policy_sha256="a" * 64, decide=lambda event: False
                    )
            return execute(action, *args, **kwargs)

        with patch.object(session, "_execute", interleave):
            self.assertEqual(session.solve(1).iterations, 1)
        self.assertFalse(session._journal.exists())
        self.assertEqual(session.resume(1).iterations, 2)

    def test_managed_crash_between_journal_and_workspace_publication(self):
        script = """
import os, sys
from pathlib import Path
import sprezzatura as sp
run = sp.Session(sys.argv[1], sys.argv[2], backend="cpu", block_size=4)
rename = os.rename
def crash(source, target):
    if Path(target) == run._workspace:
        os._exit(72)
    rename(source, target)
os.rename = crash
run.run_policy(2, policy_sha256="4"*64, decide=lambda event: False)
"""
        child = subprocess.run(
            [sys.executable, "-I", "-c", script, self.problem, self.workspace],
            check=False,
        )
        self.assertEqual(child.returncode, 72)
        session = sp.Session(self.problem, self.workspace, backend="cpu", block_size=4)
        initial = session._journal / "initial"
        generation = (initial / "CURRENT").read_text()
        seen = []

        def run(digest="4" * 64):
            return session.run_policy(
                2,
                policy_sha256=digest,
                decide=lambda event: seen.append(event.snapshot) or False,
            )

        with self.assertRaisesRegex(sp.EngineError, "identity"):
            run("b" * 64)
        self.assertFalse(self.workspace.exists())
        self.workspace.mkdir()
        with self.assertRaisesRegex(sp.EngineError, "already exists"):
            run()
        self.assertEqual(list(self.workspace.iterdir()), [])
        self.workspace.rmdir()
        result = run()
        self.assertFalse(initial.exists())
        self.assertEqual(seen[0].generation_sha256, generation)
        self.assertEqual([s.iterations for s in seen], [0, 1, 2])
        direct = sp.Session(
            self.problem, self.root / "whole", backend="cpu", block_size=4
        )
        direct.solve(2)
        self.assertEqual(result.snapshot, direct.snapshot())

    def test_managed_missing_workspace_never_replays_initial_decision(self):
        session = sp.Session(self.problem, self.workspace, backend="cpu", block_size=4)

        def run():
            return session.run_policy(0, policy_sha256="5" * 64, decide=lambda event: 1)

        with self.assertRaisesRegex(TypeError, "bool"):
            run()
        self.workspace.rename(self.root / "moved")
        with self.assertRaisesRegex(sp.EngineError, "missing managed workspace"):
            run()
        self.assertFalse(self.workspace.exists())

    def test_managed_legacy_journal_reconciles_before_advancing(self):
        import sqlite3
        from contextlib import closing

        from sprezzatura.sweeps import _Journal

        session = sp.Session(self.problem, self.workspace, backend="cpu", block_size=4)
        digest = "7" * 64
        binding = {
            "version": 1,
            "plan": asdict(session.plan),
            "policy": digest,
            "binary": session.binary_sha256,
        }
        session._journal.mkdir()
        (session._journal / "managed").write_bytes(b"WF-SWEEPS-1\n")
        with closing(sqlite3.connect(session._journal / "history.sqlite")) as db:
            _Journal(db, binding, 1, True)
        session._execute("solve", "0")
        seen = []
        session.run_policy(
            1,
            policy_sha256=digest,
            decide=lambda e: seen.append(e.snapshot.iterations) or False,
        )
        self.assertEqual(seen, [0, 1])
        self.assertEqual((session._journal / "managed").read_bytes(), b"WF-SWEEPS-1\n")

    def test_managed_sweeps_include_initial_and_terminal(self):
        session = sp.Session(
            self.problem, self.workspace, backend="cpu", block_size=4, coarse_factor=2
        )
        dig = hashlib.sha256(b"observe-v1").hexdigest()
        seen = []

        def decide(event):
            self.assertEqual(event.policy_sha256, dig)
            self.assertEqual(
                event.snapshot.generation_sha256,
                (self.workspace / "CURRENT").read_text(),
            )
            seen.append(event.snapshot)
            return False

        def run(n):
            return session.run_policy(n, policy_sha256=dig, decide=decide)

        self.assertEqual(run(0).reason, "budget")
        self.assertEqual(run(2).reason, "budget")
        self.assertEqual(run(2).snapshot, seen[-1])
        with self.assertRaisesRegex(ValueError, "reduce"):
            run(1)
        result = run(128)
        self.assertEqual(result.reason, "converged")
        self.assertEqual(run(128), result)
        self.assertEqual(
            [s.iterations for s in seen], list(range(result.snapshot.iterations + 1))
        )
        self.assertEqual(seen[-1], result.snapshot)
        whole = sp.Session(
            self.problem,
            self.root / "direct",
            backend="cpu",
            block_size=4,
            coarse_factor=2,
        )
        whole.solve(128)
        self.assertEqual(result.snapshot, whole.snapshot())

    def test_managed_crash_and_replay(self):
        # End the interpreter after the native generation is durable but
        # before Python can persist the next decision.
        script = """
import os, sys
import sprezzatura as sp
run=sp.Session(sys.argv[1],sys.argv[2],backend="cpu",block_size=4)
def interrupted(event):
    if event.snapshot.iterations==1:
        os._exit(71)
    return False
run.run_policy(4,policy_sha256="1"*64,decide=interrupted)
"""
        child = subprocess.run(
            [sys.executable, "-I", "-c", script, self.problem, self.workspace],
            check=False,
        )
        self.assertEqual(child.returncode, 71)
        session = sp.Session(
            self.problem,
            self.workspace,
            backend="cpu",
            block_size=4,
            workers=2,
            spill_rows=True,
        )
        self.assertEqual(session.snapshot().iterations, 1)
        seen = []

        def decide(event):
            seen.append(event.snapshot.iterations)
            return event.snapshot.iterations == 3

        def run(n, **kw):
            return session.run_policy(n, policy_sha256="1" * 64, decide=decide, **kw)

        self.assertEqual(run(4, cancelled=lambda: True).reason, "cancelled")
        self.assertEqual(seen, [1])
        result = run(4)
        self.assertFalse(result.snapshot.converged)
        self.assertEqual(result.reason, "policy_stop")
        self.assertEqual(run(6), result)
        self.assertEqual(seen, [1, 2, 3])
        with self.assertRaisesRegex(sp.EngineError, "managed session"):
            session.resume(1)

    def test_pending_intent_before_native_commit(self):
        import os
        from contextlib import ExitStack

        session = sp.Session(self.problem, self.workspace, backend="cpu", block_size=4)
        seen = []

        def decide(event):
            seen.append(event.snapshot.iterations)
            return False

        def run():
            return session.run_policy(1, policy_sha256="a" * 64, decide=decide)

        original = subprocess.run

        def interrupt(command, **kwargs):
            if "resume-to" in command:
                # Keep only the descriptors inherited by the orphan while
                # unwinding the consumer before the native workspace lock.
                for fd in kwargs.get("pass_fds", ()):
                    orphan.callback(os.close, os.dup(fd))
                raise InterruptedError
            return original(command, **kwargs)

        with ExitStack() as orphan:
            with (
                patch("subprocess.run", interrupt),
                self.assertRaises(InterruptedError),
            ):
                run()
            with self.assertRaisesRegex(sp.EngineError, "consumer"):
                run()
        self.assertEqual(seen, [0])
        self.assertEqual(session.snapshot().iterations, 0)
        self.assertEqual(run().snapshot.iterations, 1)
        self.assertEqual(seen, [0, 1])

    def test_cancel_revokes_unpublished_advance_after_interruption(self):
        def exercise(foreign):
            session = sp.Session(
                self.problem,
                self.root / f"pause-{foreign}",
                backend="cpu",
                block_size=4,
            )
            seen = []

            def run(pause=False):
                return session.run_policy(
                    1,
                    policy_sha256="a" * 64,
                    decide=lambda event: (
                        seen.append(event.snapshot.iterations) or False
                    ),
                    cancelled=lambda: pause,
                )

            execute = session._execute

            def interrupt(action, *args, **kwargs):
                if action == "resume-to":
                    raise InterruptedError
                return execute(action, *args, **kwargs)

            with (
                patch.object(session, "_execute", interrupt),
                self.assertRaises(InterruptedError),
            ):
                run()
            paused = run(pause=True)
            self.assertEqual(paused.reason, "cancelled")
            self.assertEqual(paused.snapshot.iterations, 0)
            self.assertEqual(run(pause=True), paused)
            self.assertEqual(seen, [0])
            if foreign:
                # Simulate a standalone writer ignoring the managed journal.
                execute("resume-to", "1")
                with self.assertRaisesRegex(sp.EngineError, "disagrees"):
                    run()
                self.assertEqual(seen, [0])
            else:
                self.assertEqual(run().snapshot.iterations, 1)
                self.assertEqual(seen, [0, 1])

        for foreign in (False, True):
            with self.subTest(foreign=foreign):
                exercise(foreign)

    def test_policy_rejects_competing_consumer_and_rewind(self):
        session = sp.Session(self.problem, self.workspace, backend="cpu", block_size=4)

        def run(policy="b" * 64):
            return session.run_policy(1, policy_sha256=policy, decide=decide)

        def decide(event):
            with self.assertRaisesRegex(sp.EngineError, "consumer"):
                run()
            return False

        initial = session.run_policy(0, policy_sha256="b" * 64, decide=decide)
        run()
        with self.assertRaisesRegex(sp.EngineError, "identity"):
            run("c" * 64)
        (self.workspace / "CURRENT").write_text(initial.snapshot.generation_sha256)
        with self.assertRaisesRegex(sp.EngineError, "disagrees"):
            run()

    def test_policy_rejects_damaged_decision_and_invalid_requests(self):
        import sqlite3
        from contextlib import closing

        session = sp.Session(self.problem, self.workspace, backend="cpu", block_size=4)

        def run():
            return session.run_policy(1, policy_sha256="3" * 64, decide=lambda e: False)

        with self.assertRaisesRegex(TypeError, "Schwarz"):
            self.session.run_policy(1, policy_sha256="3" * 64, decide=lambda e: False)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            session.run_policy(1, policy_sha256="x", decide=lambda e: False)
        self.assertFalse(self.workspace.exists())
        with self.assertRaisesRegex(TypeError, "bool"):
            session.run_policy(1, policy_sha256="3" * 64, decide=lambda e: 1)
        self.assertEqual(run().snapshot.iterations, 1)
        with closing(sqlite3.connect(session._journal / "history.sqlite")) as db, db:
            db.execute("UPDATE history SET state='{}' WHERE id=2")
        with self.assertRaisesRegex(sp.EngineError, "journal"):
            run()
        self.assertEqual(session.snapshot().iterations, 1)

    def test_execution_options(self):
        for kwargs in (
            {"workers": True},
            {"workers": 0},
            {"workers": 33},
            {"workers": 2},
            {"spill_rows": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(sp.EngineError):
                sp.inspect(self.problem, backend="cpu", **kwargs)
        spilled = sp.Session(
            self.problem, self.workspace, backend="cpu", spill_rows=True
        )
        self.assertEqual(spilled.plan, self.session.plan)
        self.assertEqual(spilled.solve(1), self.session.verify())
        self.assertEqual(self.session.resume(99), spilled.verify())

    def test_guarded_sweeps(self):
        # The first three blocks share fixed node 0 only. The last row
        # connects blocks 1, 3 and 4. Node 2 has an independent constraint.
        rows = self.root / "remote.rows"
        rows.write_text(
            "WFROWS1 1 1 5 1 5\n0 2\n"
            "1 1 2 0 -1 1 1\n1 2 2 0 -1 2 1\n"
            "1 3 2 0 -1 3 1\n1 4 2 0 -1 4 1\n"
            "1 2 3 1 1 3 -2 4 1\n"
        )
        schedule = subprocess.check_output(
            [
                "sprezzatura-native",
                "--block-size",
                "1",
                "--workers",
                "4",
                "--spill-rows",
                "schedule",
                rows,
            ]
        )
        self.assertEqual(json.loads(schedule), {"blocks": 5, "batch_ends": [3, 4, 5]})
        seq = sp.Session(rows, self.root / "serial", backend="cpu", block_size=1)
        par = sp.Session(
            rows,
            self.workspace,
            backend="cpu",
            block_size=1,
            workers=4,
            spill_rows=True,
        )
        self.assertEqual(seq.solve(1), par.solve(1))
        for _ in range(4):
            self.assertEqual(seq.resume(1), par.resume(1))
            self.assertEqual(
                (self.root / "serial/CURRENT").read_bytes(),
                (self.workspace / "CURRENT").read_bytes(),
            )

    def test_convergence_receipt_boundary(self):
        solved = self.session.solve(100)
        self.assertTrue(solved.converged)
        edge = math.nextafter(solved.rtol, math.inf)
        for relative in (1.0, math.nextafter(edge, math.inf), edge, solved.rtol):
            with self.subTest(relative=relative):
                data = asdict(solved) | {"relative_residual": relative}
                response = subprocess.CompletedProcess([], 0, stdout=json.dumps(data))
                with patch("subprocess.run", return_value=response):
                    if relative > edge:
                        with self.assertRaisesRegex(sp.EngineError, "receipt"):
                            self.session.verify()
                    else:
                        self.assertTrue(self.session.verify().converged)

    def test_wrong_problem(self):
        self.session.solve(1)
        before = (self.workspace / "CURRENT").read_bytes()
        shutil.copyfile(fixtures / "ramp.rows", self.problem)
        with self.assertRaisesRegex(sp.EngineError, "changed"):
            self.session.resume(1)
        with self.assertRaises(sp.EngineError):
            sp.Session(self.problem, self.workspace, backend="cpu").resume(1)
        self.assertEqual((self.workspace / "CURRENT").read_bytes(), before)

    def test_invalid_requests(self):
        for invalid in (-1, True, 0.5, 1_000_001):
            with self.assertRaises(ValueError):
                self.session.solve(invalid)
        self.assertFalse(self.workspace.exists())
        self.problem.write_bytes(b"truncated")
        with self.assertRaises(sp.EngineError):
            sp.inspect(self.problem, backend="cpu")


if __name__ == "__main__":
    fixtures = Path(sys.argv.pop(1)).resolve()
    unittest.main()
