import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.qualification import installed_identity as identity


class InstalledIdentity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        src = root / "candidate.py"
        src.write_text("value=1")
        self.expected = {"sample.py": src}
        self.project = {"name": "sample", "version": "1"}
        self.installed = root / "sample.py"
        self.installed.write_bytes(src.read_bytes())
        self.dist = SimpleNamespace(
            version="1", files=[Path("sample.py")], locate_file=lambda name: root / name
        )
        self.enterContext(
            patch.object(identity.metadata, "distribution", return_value=self.dist)
        )
        self.spec = SimpleNamespace(origin=str(self.installed))
        self.enterContext(
            patch.object(identity.importlib.util, "find_spec", return_value=self.spec)
        )

    def test_changed_payload(self):
        self.assertEqual(identity.check(self.project, self.expected)["files"], 1)
        self.installed.write_text("value=2")
        with self.assertRaisesRegex(ValueError, "payload mismatch"):
            identity.check(self.project, self.expected)

    def test_extra_module(self):
        self.dist.files.append(Path("extra.py"))
        with self.assertRaisesRegex(ValueError, "inventory mismatch"):
            identity.check(self.project, self.expected)

    def test_shadow(self):
        self.spec.origin = str(self.installed.parent / "stale.py")
        with self.assertRaisesRegex(ValueError, "shadowed"):
            identity.check(self.project, self.expected)

    def test_namespace_children_without_importing_package(self):
        root = self.installed.parent / "sample"
        folder = root / "scripts"
        folder.mkdir(parents=True)
        (folder / "run.py").write_bytes(self.installed.read_bytes())
        self.spec.submodule_search_locations = [str(root)]
        self.dist.files = [Path("sample/scripts/run.py")]
        expected = {"sample/scripts/run.py": self.installed}
        self.assertEqual(identity.check(self.project, expected)["files"], 1)

    def test_stale_subpackage(self):
        root = self.installed.parent / "sample"
        root.mkdir()
        (root / "child.py").write_bytes(self.installed.read_bytes())
        self.spec.submodule_search_locations = [str(root)]
        self.dist.files = [Path("sample/child.py")]
        expected = {"sample/child.py": self.installed}
        self.assertEqual(identity.check(self.project, expected)["files"], 1)
        stamp = root.stat().st_mtime_ns
        (root / "child").mkdir()
        (root / "child/__init__.py").write_text("raise RuntimeError()")
        os.utime(root, ns=(stamp, stamp))
        with self.assertRaisesRegex(ValueError, "shadowed module"):
            identity.check(self.project, expected)

    def test_version(self):
        self.dist.version = "0"
        with self.assertRaisesRegex(ValueError, "version"):
            identity.check(self.project, self.expected)


class NotebookIdentity(unittest.TestCase):
    def test_kernel_and_isolated_worker_reject_an_empty_checkout(self):
        import runpy
        import subprocess
        import sys

        script = (
            Path(__file__).resolve().parents[2]
            / "tools/qualification/installed_identity.py"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(
                FileNotFoundError, "components/core/pyproject.toml"
            ):
                runpy.run_path(str(script))["main"](root)
            result = subprocess.run(
                [sys.executable, "-I", script, "--root", root],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("components/core/pyproject.toml", result.stderr)
