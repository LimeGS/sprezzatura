"""Check runner selection with the CLI preflight's existing PyYAML dependency."""

import re
import subprocess
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
GUARD = "./.github/actions/runner-guard"
LINUX = ["self-hosted", "linux", "x64", "gpu-1", "sprezzatura-ci"]
WORKFLOWS = {
    "migration": {
        "preflight",
        "cpp",
        "pilot",
        "studio-web",
        "core-cpu",
        "cli-preflight",
        "installed-science",
        "native-arm64",
    },
    "lean-pilot": {"proofs-and-bridges"},
    "gpu-qualification": {"hardware"},
    "ci-fast": {"fast", "core", "cli", "lean"},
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
        if name == "lean":
            # Lean starts only after the fast job passes on a push to main.
            self.assertEqual(job["uses"], "./.github/workflows/lean-pilot.yml")
            self.assertEqual(job["needs"], "fast")
            self.assertIn("github.event_name == 'push'", job["if"])
            self.assertIn("'lean'", job["if"])
            return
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
        if name in {"core", "cli"}:
            self.assertEqual(job["needs"], "fast")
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
        elif name in {"core", "cli"}:
            pass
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
            install = commands.index("zarr==3.4.2")
            self.assertLess(install, commands.index("make test-ct"))
            self.assertIn(' -I -c "import zarr, vc_reader"', commands)
            for probe in ("qualification/operation_replay", "studio/studio_loopback"):
                self.assertIn(
                    f"studio/.venv/bin/python -I -B tools/{probe}.py", commands
                )
            self.assertIn(
                '--cli-python "$SCIENCE_PYTHON" --output "$RUNNER_TEMP/operations.json"',
                commands,
            )
            self.assertIn(
                "tools/qualification/operation_science.py --profile cpu", commands
            )
            self.assertIn(
                'tests/integration/correction_reference.py "$RUNNER_TEMP/grid/sprezzatura"',
                commands,
            )
            self.assertIn(
                'tests/integration/geometry_reference.py "$RUNNER_TEMP/grid/sprezzatura"',
                commands,
            )
            self.assertIn(
                'tests/integration/chart_reference.py "$RUNNER_TEMP/grid/sprezzatura"',
                commands,
            )
            self.assertIn('--cli-python "$SCIENCE_PYTHON" --postgres docker', commands)
            self.assertNotIn("STUDIO_OIDC_STORAGE_STATE", commands)
            for mode in ("--ci", "--portable"):
                self.assertIn(
                    f"tools/qualification/golden_cpu.py {mode} --output", commands
                )
        if name == "core-cpu":
            self.assertEqual(job["strategy"]["max-parallel"], "1")
            self.assertEqual(job["strategy"]["matrix"]["python"], ["3.11", "3.12"])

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
        self.assertEqual(profile["default"], "science")
        self.assertEqual(profile["options"], ["science", "native", "extended"])
        mode = gpu["on"]["workflow_dispatch"]["inputs"]["multi_gpu"]
        self.assertEqual((mode["type"], mode["default"]), ("boolean", "false"))
        migration = load(directory / "migration.yml")
        target = migration["on"]["workflow_dispatch"]["inputs"]["target"]
        self.assertEqual(target["default"], "preflight")
        action = load(ROOT / GUARD / "action.yml")
        self.check_steps(action["runs"]["steps"])
        self.assertIn(
            "tools/ci/ci_runner.py --docker", action["runs"]["steps"][0]["run"]
        )


if __name__ == "__main__":
    unittest.main()
