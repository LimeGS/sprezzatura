import tempfile
import unittest
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.ci import gpu_environment as gpu


class GpuEnvironment(unittest.TestCase):
    def test_device_preflight_checks_visibility_and_physical_identity(self):
        ids = ["00000000-0000-0000-0000-00000000000" + i for i in ("1", "2")]
        caps = [(8, 9), (8, 0)]
        cuda = SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: len(caps),
            get_device_capability=lambda i: caps[i],
            get_device_properties=lambda i: SimpleNamespace(name="gpu", uuid=ids[i]),
        )
        torch = SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda="12.8"))
        boards = "\n".join("GPU-" + item for item in ids)
        with patch("subprocess.check_output", return_value=boards) as inventory:
            self.assertEqual(gpu.architectures(torch, 1), "89")
            inventory.assert_not_called()
            self.assertEqual(gpu.architectures(torch, 2), "80;89")
            caps[1] = caps[0]
            self.assertEqual(gpu.architectures(torch, 2), "89")
            ids[1] = ids[0]
            with self.assertRaisesRegex(RuntimeError, "distinct"):
                gpu.architectures(torch, 2)
            caps.pop()
            with self.assertRaisesRegex(ValueError, "2 usable"):
                gpu.architectures(torch, 2)
            cuda.is_available = lambda: False
            with self.assertRaisesRegex(ValueError, "1 usable"):
                gpu.architectures(torch, 1)

    def test_cu128_installer_profile(self):
        versions = {}
        for filename in ("cli-cu128.txt", "slim-cu128.txt"):
            for line in (gpu.CLI / "docker" / filename).read_text().splitlines():
                if "==" in line and not line.startswith((" ", "#")):
                    name, version = line.split()[0].split("==")
                    versions[name] = version
        self.assertEqual(versions["torch"], "2.10.0+cu128")
        self.assertEqual(versions["nvidia-cublas-cu12"], "12.8.4.1")
        self.assertEqual(versions["nvidia-cuda-nvcc-cu12"], "12.8.93")
        with patch.object(metadata, "version", side_effect=versions.__getitem__):
            gpu.verify("12.8")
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
                with (
                    self.subTest(name=name),
                    patch.dict(versions, {name: "wrong"}),
                    self.assertRaisesRegex(ValueError, name),
                ):
                    gpu.verify("12.8")

    def test_standalone_extra_and_cross_profile_mismatch(self):
        versions = gpu.gpu_pins("12.9")
        self.assertEqual(versions["nvidia-cublas-cu12"], "12.9.2.10")
        with patch.object(metadata, "version", side_effect=versions.__getitem__):
            gpu.verify("12.9")
            versions["nvidia-cublas-cu12"] = "12.8.4.1"
            with self.assertRaisesRegex(ValueError, "nvidia-cublas-cu12"):
                gpu.verify("12.9")
        for cuda in ("12.8", "12.9"):
            with (
                self.subTest(cuda=cuda),
                patch.object(
                    metadata,
                    "version",
                    side_effect=metadata.PackageNotFoundError("missing"),
                ),
                self.assertRaises(metadata.PackageNotFoundError),
            ):
                gpu.verify(cuda)
        for cuda in (None, "13.5"):
            with (
                self.subTest(cuda=cuda),
                self.assertRaisesRegex(ValueError, "Unsupported"),
            ):
                gpu.verify(cuda)

    def test_rejects_partial_duplicate_and_unpinned_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docker").mkdir()
            (root / "pyproject.toml").write_bytes(
                (gpu.CLI / "pyproject.toml").read_bytes()
            )
            (root / "docker/cli-cu128.txt").write_bytes(
                (gpu.CLI / "docker/cli-cu128.txt").read_bytes()
            )
            slim = (gpu.CLI / "docker/slim-cu128.txt").read_text()
            with patch.object(gpu, "CLI", root):
                for content in (
                    "",
                    slim + slim,
                    slim.replace("nvidia-cudss-cu12==", "nvidia-cudss-cu12>="),
                ):
                    (root / "docker/slim-cu128.txt").write_text(content)
                    with self.assertRaises(ValueError):
                        gpu.gpu_pins("12.8")

    def test_rejects_missing_transitive_pin_and_duplicate_extra(self):
        original = Path.read_text

        def altered(path):
            text = original(path)
            if path.name == "pyproject.toml":
                return text.replace(
                    "cuda-slim = [", 'cuda-slim = ["cupy-cuda12x==1.2.3",'
                )
            if path.name == "cli-cu128.txt":
                return "\n".join(
                    line
                    for line in text.splitlines()
                    if not line.startswith("nvidia-cudnn-cu12==")
                )
            return text

        with patch.object(Path, "read_text", altered):
            with self.assertRaisesRegex(ValueError, "nvidia-cudnn-cu12"):
                gpu.gpu_pins("12.8")
            with self.assertRaisesRegex(ValueError, "cupy-cuda12x"):
                gpu.gpu_pins("12.9")
