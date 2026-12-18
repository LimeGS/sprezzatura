"""Check runner selection and require direct native integration."""

import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
GUARD = "./.github/actions/runner-guard"
LINUX = ["self-hosted", "linux", "x64", "gpu-1", "sprezzatura-ci"]
WORKFLOWS = {
    "migration": {
        "preflight",
        "native-sanitizers",
        "cpp",
        "pilot",
        "studio-web",
        "core-cpu",
        "installed-science",
        "native-arm64",
    },
    "lean-pilot": {"proofs-and-bridges"},
    "gpu-qualification": {"hardware"},
    "ci-fast": {"fast"},
    "pages": {"site"},
}
EVENTS = {
    "migration": {"schedule", "workflow_dispatch"},
    "lean-pilot": {"workflow_call", "schedule", "workflow_dispatch"},
    "gpu-qualification": {"workflow_dispatch"},
    "ci-fast": {"pull_request", "push", "workflow_dispatch"},
    "pages": {"push", "workflow_dispatch"},
}


def load(path: Path) -> dict:
    # Keep the Actions keys "on" and "if" as strings.
    return yaml.load(path.read_text(), Loader=yaml.BaseLoader)


class WorkflowTests(unittest.TestCase):
    def check_steps(self, steps: list[dict]) -> None:
        for step in steps:
            if "uses" in step and step["uses"] != GUARD:
                self.assertRegex(step["uses"], r"^actions/[-\w/]+@[a-f0-9]{40}$")
            if command := step.get("run"):
                self.assertNotRegex(command, r"\bsudo\b|apt-get|--with-deps")
                command = re.sub(r"\$\{\{.*?\}\}", "placeholder", command)
                subprocess.run(["bash", "-n"], input=command, text=True, check=True)

    def test_active_workflows(self):
        paths = list((ROOT / ".github/workflows").glob("*.y*ml"))
        self.assertCountEqual([path.stem for path in paths], WORKFLOWS)
        for path in paths:
            workflow = load(path)
            self.assertEqual(set(workflow["on"]), EVENTS[path.stem])
            if "push" in workflow["on"]:
                self.assertEqual(workflow["on"]["push"]["branches"], ["main"])
            self.assertEqual(workflow["permissions"], {"contents": "read"})
            concurrency = workflow["concurrency"]
            self.assertIn("sprezzatura-gpu-1", concurrency["group"])
            if path.stem == "ci-fast":
                # Only a newer commit of the same change replaces a queued fast run.
                self.assertIn("pull_request.number || github.ref", concurrency["group"])
                self.assertEqual(concurrency["cancel-in-progress"], "true")
            else:
                self.assertEqual(concurrency["queue"], "max")
                self.assertEqual(concurrency["cancel-in-progress"], "false")
            env = workflow["env"]
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
            for key in ("CMAKE_BUILD_PARALLEL_LEVEL", "MAX_JOBS"):
                self.assertEqual(env[key], "4")
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                self.assertEqual(env[key], "1")
            self.assertEqual(set(workflow["jobs"]), WORKFLOWS[path.stem])
            for name, job in workflow["jobs"].items():
                with self.subTest(workflow=path.name, job=name):
                    self.check_job(name, job)

    def check_job(self, name: str, job: dict) -> None:
        self.assertGreater(int(job["timeout-minutes"]), 0)
        predicate = job["if"]
        clauses = [
            "github.repository == 'LimeGS/sprezzatura'",
            "github.event.repository.private",
        ]
        if name not in WORKFLOWS["ci-fast"]:
            clauses.append("github.ref == 'refs/heads/main'")
        for clause in clauses:
            self.assertIn(clause, predicate)
        if name == "fast":
            # Pull requests from forks never reach the private runner.
            self.assertIn("vars.SPREZZATURA_CI_READY == 'true'", predicate)
            self.assertIn(
                "github.event.pull_request.head.repo.full_name == github.repository",
                predicate,
            )
        checkout, setup, *_ = job["steps"]
        self.assertTrue(checkout["uses"].startswith("actions/checkout@"))
        self.assertEqual(checkout["with"]["persist-credentials"], "false")
        self.check_steps(job["steps"])
        if name == "native-arm64":
            self.assertEqual(
                job["runs-on"], ["self-hosted", "macOS", "ARM64", "sprezzatura-ci"]
            )
            self.assertIn("vars.SPREZZATURA_MACOS_READY == 'true'", predicate)
            self.assertIn("inputs.target == 'macos'", predicate)
            return
        self.assertEqual(job["runs-on"], LINUX)
        self.assertEqual(setup["uses"], GUARD)
        self.assertEqual(
            setup.get("with", {}).get("docker") == "true",
            name in {"pilot", "installed-science", "preflight"},
        )
        if name == "preflight":
            self.assertIn("github.event_name == 'workflow_dispatch'", predicate)
            self.assertIn("inputs.target == 'preflight'", predicate)
        else:
            self.assertIn("vars.SPREZZATURA_CI_READY == 'true'", predicate)
        if name == "site":
            # Only the Pages job may write, and only its own deployment.
            self.assertEqual(
                job["permissions"],
                {"contents": "read", "pages": "write", "id-token": "write"},
            )
            self.assertEqual(job["environment"]["name"], "github-pages")
            self.assertEqual(
                job["steps"][-1].get("if"), "vars.SPREZZATURA_PAGES_READY == 'true'"
            )
        if name == "hardware":
            self.assertIn("inputs.reviewed_sha == github.sha", predicate)
        if name == "installed-science":
            commands = "\n".join(s.get("run", "") for s in job["steps"])
            for probe in (
                "-DCMAKE_BUILD_TYPE=Release",
                "-DWF_WORKFLOW=ON",
                "-DWF_CT=ON",
                "-DWF_WERROR=ON",
                "-DWF_FUZZ=ON",
                "uv sync --frozen",
                "npm run build",
                "tools/ci/native_studio.sh",
            ):
                self.assertIn(probe, commands)
            # Preserve unfiltered Release coverage when fast CI checks only a subset.
            self.assertIn(
                'ctest --test-dir "$RUNNER_TEMP/grid" --output-on-failure --no-tests=error --output-junit "$RUNNER_TEMP/native.xml"',
                commands.splitlines(),
            )
            self.assertNotIn("components/cli", commands)
            self.assertNotIn("components/core", commands)
            self.assertNotIn("core-reference", commands)
            self.assertNotIn("WINDING_FIELD_CLI", commands)
            script = (ROOT / "tools/ci/native_studio.sh").read_text()
            for probe in (
                "native_queue.py",
                "generate_client.py --check",
                "playwright.engine.config.ts",
                "worker --root",
            ):
                self.assertIn(probe, script)
        if name == "core-cpu":
            self.assertEqual(job["strategy"]["max-parallel"], "1")
            self.assertEqual(job["strategy"]["matrix"]["python"], ["3.11", "3.12"])

    def test_fast_budget_and_long_checks(self):
        directory = ROOT / ".github/workflows"
        fast = load(directory / "ci-fast.yml")["jobs"]["fast"]
        self.assertLessEqual(int(fast["timeout-minutes"]), 15)
        commands = "\n".join(step.get("run", "") for step in fast["steps"])
        for check in (
            "make check-fast",
            "make docs-check",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DWF_WERROR=ON",
            "-DWF_WORKFLOW=OFF",
            "-DWF_CT=ON",
            "-DWF_NN=ON",
            'make verify-pilot PYTHON=python BINARY="$RUNNER_TEMP/fast/sprezzatura-native"',
        ):
            self.assertIn(check, commands)
        self.assertIn(
            'ctest --test-dir "$RUNNER_TEMP/fast" --parallel 4 --output-on-failure --no-tests=error',
            commands.splitlines(),
        )
        self.assertNotRegex(commands, r"WF_SANITIZE|WF_TSAN|clang-tidy|pytest")
        jobs = load(directory / "migration.yml")["jobs"]
        for name, checks in {
            "pilot": ("bash tools/ci/run_coverage.sh", "--min-line-coverage 10"),
            "native-sanitizers": ("-DWF_FUZZ=ON",),
            "core-cpu": (
                "--prepare-core",
                "reference-packages",
                "--with-reference",
                "mypy",
                "pytest",
            ),
            "installed-science": (
                "bash tools/ci/run_clang_tidy.sh",
                "clang-tidy-19",
                "clang-tidy-17",
                "ruff check",
                "ruff format",
                "pytest",
            ),
        }.items():
            self.assertIn("github.event_name == 'schedule'", jobs[name]["if"])
            self.assertIn("inputs.target == 'linux'", jobs[name]["if"])
            for check in checks:
                self.assertIn(check, str(jobs[name]["steps"]))

        asan, tsan = jobs["native-sanitizers"]["steps"][-2:]
        for step, build, option in (
            (asan, "sanitized", "WF_SANITIZE"),
            (tsan, "tsan", "WF_TSAN"),
        ):
            self.assertIn(f"-D{option}=ON", step["run"])
            self.assertIn("-DWF_WERROR=ON", step["run"])
            self.assertIn("-DWF_CT=ON", step["run"])
            self.assertIn(f'ctest --test-dir "$RUNNER_TEMP/{build}"', step["run"])
            self.assertIn("--no-tests=error", step["run"])
        self.assertIn("halt_on_error=1", asan["env"]["UBSAN_OPTIONS"])
        self.assertIn("halt_on_error=1", tsan["env"]["TSAN_OPTIONS"])
        self.assertIn(
            "-R '^(grid-operators|field-solver|workflow-events|workflow-afv|"
            "workflow-stream_verify|workflow-safe_io|workflow-worker|workflow-queue|"
            "workflow-sdk|nn)$'",
            tsan["run"],
        )

    def test_extended_gpu_wheels(self):
        pins = subprocess.check_output(
            ["bash", str(ROOT / "tools/ci/ci_accelerators.sh"), "--pins"], text=True
        )
        names = set()
        for line in pins.replace("\\\n", " ").splitlines():
            requirement, *hashes = line.split()
            self.assertRegex(requirement, r"^[a-z0-9-]+==[\w.+]+$")
            name = requirement.split("==")[0]
            self.assertNotIn(name, names)
            names.add(name)
            self.assertTrue(hashes)
            for digest in hashes:
                self.assertRegex(digest, r"^--hash=sha256:[0-9a-f]{64}$")
        self.assertTrue({"torch", "triton", "nvidia-cudss-cu12"} <= names)

    def test_dispatch_defaults_and_guard(self):
        directory = ROOT / ".github/workflows"
        gpu = load(directory / "gpu-qualification.yml")
        profile = gpu["on"]["workflow_dispatch"]["inputs"]["profile"]
        self.assertEqual(profile["default"], "extended")
        self.assertEqual(profile["options"], ["native", "extended"])
        mode = gpu["on"]["workflow_dispatch"]["inputs"]["multi_gpu"]
        self.assertEqual((mode["type"], mode["default"]), ("boolean", "false"))
        migration = load(directory / "migration.yml")
        target = migration["on"]["workflow_dispatch"]["inputs"]["target"]
        self.assertEqual(target["default"], "preflight")
        action = load(ROOT / GUARD / "action.yml")
        self.check_steps(action["runs"]["steps"])
        self.assertIn(
            "bash tools/ci/ci_runner.sh --docker", action["runs"]["steps"][0]["run"]
        )


class NativeChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.build = Path(tmp.name)

    def run_check(self, tool, *options):
        return subprocess.run(
            ["bash", ROOT / f"tools/ci/{tool}.sh", "--build", self.build, *options],
            check=False,
            cwd=self.build,
            env=os.environ | {"TMPDIR": str(self.build)},
            capture_output=True,
            text=True,
        )

    def test_tidy_filters_arguments_and_propagates_diagnostics(self):
        fake = self.build / "fake tidy"
        fake.write_text(
            "#!/bin/bash\nset -eu\n"
            '[[ $1 == -p && $3 == "--config-file=$PWD/.clang-tidy" && '
            '$4 == "--warnings-as-errors=*" && $9 == "$PWD/engine/src/workflow/json.cpp" ]]\n'
            'cp "$2/compile_commands.json" "$TMPDIR/clean.json"\n'
            "echo diagnostic >&2\nexit 9\n"
        )
        fake.chmod(0o700)
        entry = {
            "directory": str(ROOT / "engine/src"),
            "file": "workflow/json.cpp",
            "command": "ccache c++ -pipe -Werror -fsanitize=address '-DNAME=a b' "
            "'$(touch EXPANDED)' -c workflow/json.cpp",
        }
        sdk = [
            "sccache",
            "c++",
            "-DSPREZZATURA_SDK",
            "--coverage",
            "-c",
            entry["file"],
        ]
        database = [
            entry,
            entry,
            entry | {"arguments": sdk},
            entry | {"file": "workflow/afv.cpp"},
            entry | {"file": "workflow/ignored.cu"},
            entry | {"file": "../tests/ignored.cpp"},
            entry | {"file": "sampling/ct.cpp"},
        ]
        (self.build / "compile_commands.json").write_text(json.dumps(database))
        result = self.run_check(
            "run_clang_tidy",
            "--clang-tidy",
            fake,
            "--jobs",
            "1",
            "--files",
            ROOT / "engine/src/workflow",
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("failed on 2/2", result.stderr)
        self.assertIn("json.cpp [SDK] (exit 9)", result.stderr)
        self.assertEqual(result.stderr.count("diagnostic"), 2)
        self.assertFalse((self.build / "EXPANDED").exists())
        first, second = json.loads((self.build / "clean.json").read_text())
        self.assertNotIn("command", first)
        self.assertEqual(
            first["arguments"],
            ["c++", "-DNAME=a b", "$(touch EXPANDED)", "-c", entry["file"]],
        )
        self.assertEqual(
            second["arguments"], ["c++", "-DSPREZZATURA_SDK", "-c", entry["file"]]
        )

    def test_coverage_merges_source_lines_and_enforces_the_threshold(self):
        fake = self.build / "fake gcov"
        fake.write_text(
            "#!/bin/bash\nset -eu\n"
            '[[ $1 == --json-format && $2 == --stdout && $PWD == "$TMPDIR" ]]\n'
            'cat "$3"\n'
        )
        fake.chmod(0o700)
        source = "engine/src/workflow/json.cpp"

        def record(name, count):
            return {
                "file": str(name),
                "lines": [{"line_number": 1, "count": count}],
            }

        a = [record(source, 0), record("engine/tests/tests.cpp", 1)]
        b = [
            record(ROOT / source, 2),
            record("apps/native/main.cpp", 0),
            record("engine/include/wf/json.hpp", 0),
            record("engine/fuzz/test.cpp", 1),
            record("engine/../../outside.cpp", 1),
        ]
        (self.build / "a.gcda").write_text(json.dumps({"files": a}))
        (self.build / "b.gcda").write_text(json.dumps({"files": b}))
        (self.build / "empty.gcda").touch()
        skip = self.build / "engine/tests"
        skip.mkdir(parents=True)
        (skip / "skip.gcda").write_text("invalid")
        result = self.run_check(
            "run_coverage",
            "--gcov",
            fake,
            "--min-line-coverage=33.34",
            "--json-out",
            "results/coverage.json",
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("33.33% is below threshold 33.34%", result.stderr)
        report = json.loads((self.build / "results/coverage.json").read_text())
        self.assertEqual(report, json.loads(result.stdout))
        self.assertEqual(report["tool"], "fake gcov")
        self.assertEqual(report["gcda_files"], 3)
        self.assertEqual(report["files_measured"], 3)
        self.assertEqual(report["lines_total"], 3)
        self.assertEqual(report["lines_covered"], 1)
        self.assertEqual(report["line_coverage_pct"], 33.33)
        self.assertEqual(
            report["per_directory"]["engine/src/workflow"]["line_coverage_pct"], 100
        )


if __name__ == "__main__":
    unittest.main()
