"""Exercise the Bash preflight in an isolated interpreter with synthetic metadata and devices."""

import os
import shutil
import subprocess
import tempfile
import unittest
import venv
from pathlib import Path

CI = Path(__file__).resolve().parents[2] / "tools/ci"


class GpuEnvironment(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        directory = self.root / "checkout/tools/ci"
        directory.mkdir(parents=True)
        self.guard = directory / "gpu_environment.sh"
        shutil.copy(CI / self.guard.name, self.guard)
        self.locks = directory / "locks"
        self.locks.mkdir()
        for lock in (CI / "locks").glob("*cu12*"):
            shutil.copy(lock, self.locks)
        prefix = self.root / "science"
        venv.EnvBuilder(symlinks=True, with_pip=False).create(prefix)
        self.py = prefix / "bin/python"
        self.site = prefix / "lib/python3.12/site-packages"

    def pins(self, cuda, error=None):
        result = subprocess.run(
            check=False,
            args=[
                "bash",
                "-c",
                'source "$1"\ngpu_pins "$2" "$3"',
                "test",
                self.guard,
                self.py,
                cuda,
            ],
            text=True,
            capture_output=True,
        )
        if error is not None:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        return dict(row.split("==") for row in result.stdout.splitlines())

    def install(self, versions):
        for name, version in versions.items():
            dist = self.site / f"{name.replace('-', '_')}-1.dist-info"
            dist.mkdir(exist_ok=True)
            (dist / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n")

    def check(self, *options, error=None, **env):
        result = subprocess.run(
            ["bash", self.guard, self.py, *options],
            check=False,
            env=os.environ | {"PATH": f"{self.root}:{os.environ['PATH']}"} | env,
            text=True,
            capture_output=True,
        )
        if error is None:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
        return result.stdout.strip()

    def test_device_preflight_checks_visibility_and_physical_identity(self):
        ids = ["00000000-0000-0000-0000-00000000000" + i for i in ("1", "2")]
        (self.guard.parent.parent / "qualification").symlink_to(
            CI.parent / "qualification"
        )
        self.install(self.pins("12.8"))
        (self.site / "torch.py").write_text(
            """
import os
from types import SimpleNamespace
version = SimpleNamespace(cuda="12.8")
caps = [(8, 9), (8, int(os.getenv("MINOR", "0")))]
cuda = SimpleNamespace(
    is_available=lambda: os.getenv("AVAILABLE", "yes") == "yes",
    device_count=lambda: int(os.getenv("COUNT", "2")),
    get_device_capability=lambda i: caps[i],
    get_device_properties=lambda i: SimpleNamespace(name="gpu", uuid=os.environ[f"ID{i}"]),
)
"""
        )
        runtime = self.site / "winding_field"
        runtime.mkdir()
        (runtime / "tifxyz_runtime.py").write_text(
            "import os\ndef memory_report():\n"
            "    return dict(known=True, errors=[], effective_headroom_bytes=int(os.getenv('FREE', '1')))\n"
        )
        for command, body in (
            ("nvcc", "exit 92"),
            (
                "nvidia-smi",
                (
                    'echo called >> "${0%/*}/called"\n'
                    f"echo GPU-{ids[0]}\necho GPU-{ids[1]}"
                ),
            ),
        ):
            tool = self.root / command
            tool.write_text("#!/bin/bash\n" + body + "\n")
            tool.chmod(0o700)

        def probe(count, **changes):
            env = {"ID0": ids[0], "ID1": ids[1], "CUDACXX": "nvcc"} | changes
            return self.check(self.root / "out", "--devices", str(count), **env)

        self.assertEqual(probe(1), "89")
        self.assertFalse((self.root / "called").exists())
        self.assertEqual(probe(2), "80;89")
        self.assertEqual(probe(2, MINOR="9"), "89")
        probe(2, ID1=ids[0], error="distinct")
        probe(2, COUNT="1", error="2 usable")
        probe(1, AVAILABLE="no", error="1 usable")
        probe(1, FREE="0", error="headroom")
        self.check(self.guard.parent, error="outside the checkout")

    def test_cu128_installer_profile(self):
        versions = {}
        for filename in ("cli-cu128.txt", "slim-cu128.txt"):
            for line in (self.locks / filename).read_text().splitlines():
                if "==" in line and not line.startswith((" ", "#")):
                    name, version = line.split()[0].split("==")
                    versions[name] = version
        self.assertEqual(versions["torch"], "2.10.0+cu128")
        self.assertEqual(versions["nvidia-cublas-cu12"], "12.8.4.1")
        self.assertEqual(versions["nvidia-cuda-nvcc-cu12"], "12.8.93")
        self.install(versions)
        self.check("--verify", "12.8")
        for name in (
            "torch",
            "triton",
            "torchvision",
            "cuda-toolkit",
            "nvidia-cudss-cu12",
            "nvidia-cudnn-cu12",
            "nvidia-cuda-nvcc-cu12",
            "nvidia-cublas-cu12",
            "nvidia-cuda-runtime-cu12",
            "nvidia-cuda-nvrtc-cu12",
        ):
            with self.subTest(name=name):
                self.install({name: "wrong"})
                self.check("--verify", "12.8", error=name)
                self.install({name: versions[name]})

    def test_standalone_extra_and_cross_profile_mismatch(self):
        for cuda in ("12.8", "12.9"):
            self.check("--verify", cuda, error="PackageNotFoundError")
        for cuda in ("None", "13.5"):
            self.check("--verify", cuda, error="Unsupported")
        versions = self.pins("12.9")
        self.assertEqual(versions["nvidia-cublas-cu12"], "12.9.2.10")
        self.install(versions)
        self.check("--verify", "12.9")
        self.install({"nvidia-cublas-cu12": "12.8.4.1"})
        self.check("--verify", "12.9", error="nvidia-cublas-cu12")

    def test_rejects_partial_duplicate_and_unpinned_lock(self):
        path = self.locks / "slim-cu128.txt"
        slim = path.read_text()
        for content in (
            "",
            slim + slim,
            slim.replace("nvidia-cudss-cu12==", "nvidia-cudss-cu12>="),
        ):
            path.write_text(content)
            self.pins("12.8", error="CUDA 12.8")

    def test_rejects_missing_transitive_pin_and_duplicate_extra(self):
        path = self.locks / "slim-cu129.toml"
        path.write_text(
            path.read_text().replace(
                "cuda-slim = [", 'cuda-slim = ["cupy-cuda12x==1.2.3",'
            )
        )
        path = self.locks / "cli-cu128.txt"
        path.write_text(
            "\n".join(
                line
                for line in path.read_text().splitlines()
                if not line.startswith("nvidia-cudnn-cu12==")
            )
        )
        self.pins("12.8", error="nvidia-cudnn-cu12")
        self.pins("12.9", error="cupy-cuda12x")
