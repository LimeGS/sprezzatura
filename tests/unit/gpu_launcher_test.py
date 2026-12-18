"""Offline launcher checks. No CUDA or release receipts are produced."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(sys.platform == "linux", "Linux GPU host")
class GpuLauncher(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name).resolve()
        self.root = self.path / "repo"
        (self.root / "tools/ci").mkdir(parents=True)
        for script in ("prepare_gpu.sh", "qualify_gpu.sh", "ci_gpu.sh"):
            shutil.copy(
                Path(__file__).resolve().parents[2] / "tools/ci" / script,
                self.root / "tools/ci",
            )
        self.script(
            "repo/tools/ci/gpu_environment.sh",
            """
test "$1" = "$SCIENCE_PYTHON"
test "$2" = "$OUT"
test "$3" = --devices
echo "$4" > "$OUT-devices"
echo "${CUDA_VISIBLE_DEVICES-}" > "$OUT-visible"
echo 89
""",
        )
        for cmd in (
            ["init", "-q"],
            ["add", "tools"],
            [
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "commit",
                "-qm",
                "fixture",
            ],
        ):
            subprocess.run(["git", *cmd], cwd=self.root, check=True)
        self.sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=self.root, text=True
        ).strip()
        self.out = self.path / "out"
        self.env = dict(
            os.environ, SCIENCE_PYTHON=str(self.path / "science"), OUT=str(self.out)
        )
        self.env.pop("CUDAARCHS", None)
        self.script(
            "science",
            """
case "$2" in
    tools/qualification/installed_identity.py) exit 0 ;;
    *) exit 91 ;;
esac
""",
        )
        self.script(
            "make",
            """
test "$CUDAARCHS" = 89
if [[ -n $CHANGE_CHECKOUT ]]; then echo changed > tools/ci/qualify_gpu.sh; fi
echo "$1" >> "$OUT-campaigns"
cd "$OUT"
mkdir "$1"
cd "$1"
echo '{}' > result.json
sha256sum result.json > SHA256
if [[ $1 == test-cuda && -n $INJECT_FAILURE ]]; then exit 1; fi
""",
        )

    def script(self, name, body):
        path = self.path / name
        path.write_text("#!/bin/bash\nset -e\n" + body)
        path.chmod(0o700)

    def launch(self, *args):
        return subprocess.run(
            ["bash", "tools/ci/qualify_gpu.sh", self.sha, *args],
            cwd=self.root,
            env=self.env,
            check=False,
            capture_output=True,
            text=True,
        )

    def dispatch(self, multi, **extra):
        self.script(
            "nvidia-smi",
            """
case "$1 $2" in
    "--id=0 --query-gpu=uuid,utilization.gpu") echo "$FIRST, ${UTILIZATION:-0}" ;;
    "--id=1 --query-gpu=uuid,utilization.gpu") echo "$SECOND, 0" ;;
    "--id=$FIRST --query-compute-apps=pid") echo "$BUSY_ZERO"; exit "${QUERY_EXIT:-0}" ;;
    "--id=$SECOND --query-compute-apps=pid") echo "$BUSY_ONE" ;;
    "--id=$FIRST --query-gpu=compute_cap") echo "${CAP_ZERO:-8.9}" ;;
    "--id=$SECOND --query-gpu=compute_cap") echo "${CAP_ONE:-9.0}" ;;
    *) exit 93 ;;
esac
""",
        )
        env = self.env | {
            "FIRST": "GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
            "SECOND": "GPU-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
            "BUSY_ONE": "2761",
            "CUDA_VISIBLE_DEVICES": "",
            "PATH": f"{self.path}:{os.environ['PATH']}",
        }
        if not (self.path / "nvcc").exists():
            # Stop before any CUDA build, after the actual launcher selected devices.
            self.script(
                "nvcc", 'echo "$CUDA_VISIBLE_DEVICES" > "$OUT-visible"\nexit 17\n'
            )
        result = subprocess.run(
            ["bash", "tools/ci/ci_gpu.sh", self.sha, multi],
            cwd=self.root,
            env=env | extra,
            check=False,
            capture_output=True,
            text=True,
        )
        return result, env

    def mock_toolkit(self):
        self.script("cmake", "exit 0\n")
        self.script(
            "nvcc",
            """
case "$1" in
    --version) exit 0 ;;
    --list-gpu-code) printf 'sm_89\\nsm_90\\n' ;;
    *) printf '%s\\n' "$@" > "$OUT/flags"; exit 18 ;;
esac
""",
        )

    def test_compiles_for_each_selected_architecture(self):
        self.mock_toolkit()
        result, env = self.dispatch("true", GPU_PROFILE="native", BUSY_ONE="")
        self.assertEqual(result.returncode, 18, result.stderr)
        flags = (self.out / "flags").read_text().splitlines()
        self.assertEqual(
            [f for f in flags if f.startswith("-gencode")],
            [
                "-gencode=arch=compute_89,code=sm_89",
                "-gencode=arch=compute_90,code=sm_90",
            ],
        )
        self.assertEqual(
            (self.out / "receipts/architectures.csv").read_text().splitlines(),
            [env["FIRST"] + ",8.9", env["SECOND"] + ",9.0"],
        )

    def test_unsupported_architecture_stops_before_compilation(self):
        self.mock_toolkit()
        result, _ = self.dispatch("false", GPU_PROFILE="native", CAP_ZERO="12.0")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("does not support sm_120", result.stderr)
        self.assertFalse((self.out / "flags").exists())

    def test_native_resolves_nvcc_before_invoking_it(self):
        self.script("compiler", 'echo "$0" > "$OUT/compiler-path"\nexit 17\n')
        (self.path / "nvcc").symlink_to("compiler")
        result, _ = self.dispatch("false", GPU_PROFILE="native")
        self.assertEqual(result.returncode, 17, result.stderr)
        self.assertEqual(
            (self.out / "compiler-path").read_text().strip(),
            str(self.path / "compiler"),
        )

    def test_ci_single_allows_other_card_in_use(self):
        result, env = self.dispatch("false")
        self.assertEqual(result.returncode, 17, result.stderr)
        self.assertEqual((self.path / "out-visible").read_text().strip(), env["FIRST"])
        self.assertEqual((self.out / "receipts/revision").read_text().strip(), self.sha)

    def test_ci_dual_requires_two_free_cards(self):
        for multi, changes in (
            ("", {}),
            ("false", {"FIRST": "N/A"}),
            ("false", {"BUSY_ZERO": "555"}),
            ("false", {"UTILIZATION": "100"}),
            ("false", {"UTILIZATION": "N/A"}),
            ("false", {"QUERY_EXIT": "1"}),
            ("true", {}),
            (
                "true",
                {"SECOND": "GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", "BUSY_ONE": ""},
            ),
        ):
            with self.subTest(multi=multi, changes=changes):
                self.assertNotEqual(self.dispatch(multi, **changes)[0].returncode, 0)
                self.assertFalse(self.out.exists())
        result, env = self.dispatch("true", BUSY_ONE="")
        self.assertEqual(result.returncode, 17, result.stderr)
        self.assertEqual(
            (self.path / "out-visible").read_text().strip(),
            f"{env['FIRST']},{env['SECOND']}",
        )
        self.assertEqual((self.out / "receipts/revision").read_text().strip(), self.sha)

    def test_single_device_requires_explicit_opt_in(self):
        self.assertNotEqual(self.launch("--unknown").returncode, 0)
        self.assertFalse(self.out.exists())
        result = self.launch("--single")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("unverified", result.stderr)
        self.assertEqual((self.path / "out-devices").read_text(), "1\n")
        self.assertEqual((self.path / "out-campaigns").read_text(), "test-cuda\n")
        self.assertFalse((self.out / "receipts/test-multigpu").exists())

    def test_default_requires_both_and_propagates_failure(self):
        self.env["INJECT_FAILURE"] = "yes"
        self.assertNotEqual(self.launch().returncode, 0)
        self.assertEqual((self.path / "out-devices").read_text(), "2\n")
        self.assertEqual(
            (self.path / "out-campaigns").read_text(), "test-cuda\ntest-multigpu\n"
        )

    def test_rejects_a_checkout_modified_during_the_run(self):
        self.env["CHANGE_CHECKOUT"] = "yes"
        result = self.launch("--single")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("changed during qualification", result.stderr)

    def test_preparation_refuses_existing_or_internal_directories(self):
        for target in (self.path, self.root / "work", self.path / ".." / "other"):
            result = subprocess.run(
                ["bash", "tools/ci/prepare_gpu.sh", self.sha, target],
                cwd=self.root,
                env=self.env,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("outside the checkout", result.stderr)
        self.assertFalse((self.root / "work").exists())
