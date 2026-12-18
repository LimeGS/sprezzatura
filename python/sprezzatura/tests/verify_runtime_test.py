"""Reject a shadowed or modified installation before the first SDK import."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Runtime(unittest.TestCase):
    def setUp(self):
        storage = tempfile.TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        self.root = Path(storage.name)

    def test_prepared_module_cannot_be_shadowed(self):
        from python.sprezzatura.verify_runtime import verify_modules

        sdk = self.root / "sprezzatura"
        sdk.mkdir()
        target = sdk / "prepared.py"
        target.write_text("raise RuntimeError()")
        members = ["sprezzatura/prepared.py"]
        verify_modules(self.root, members)
        stamp = sdk.stat().st_mtime_ns
        (sdk / "prepared").mkdir()
        (sdk / "prepared/__init__.py").write_text("raise RuntimeError()")
        os.utime(sdk, ns=(stamp, stamp))
        with self.assertRaisesRegex(ValueError, "shadowed SDK"):
            verify_modules(self.root, members)

    def test_failure_precedes_sdk_import(self):
        prefix = self.root / "env"
        venv.EnvBuilder(symlinks=True).create(prefix)
        env = {
            "PATH": str(prefix / "bin") + os.pathsep + os.defpath,
            "WF_SOLVER_LIBRARY": str(prefix / "lib/libwf_solver.so"),
            "WF_CUDA_LIBRARY": str(prefix / "lib/libwf_cuda.so"),
        }
        verifier = self.root / "verify_native.sh"
        verifier.write_bytes((ROOT / "deploy/native/verify_native.sh").read_bytes())
        adapter = self.root / "verify_runtime.py"
        adapter.write_bytes((ROOT / "python/sprezzatura" / adapter.name).read_bytes())
        binary = prefix / "bin/sprezzatura-native"
        ct = prefix / "lib/libwf_ct.so"
        for path in (binary, prefix / "lib/libwf_solver.so", ct):
            path.write_text(path.name)
            (self.root / f"{path.stem}.sha256").write_text(f"{sha(path)}  {path}\n")
        binary.chmod(0o755)
        version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        site = prefix / "lib" / version / "site-packages"
        info = site / "sprezzatura-1.dist-info"
        info.mkdir()
        (info / "METADATA").write_text("Name: sprezzatura\nVersion: 1\n")
        sdk = site / "sprezzatura"
        sdk.mkdir()
        marker = self.root / "imported"
        init = sdk / "__init__.py"
        init.write_text(f"open({str(marker)!r}, 'w').close()\n")
        module = sdk / "prepared.py"
        module.write_text("")
        wheel = "sprezzatura-1-py3-none-any.whl"
        digest = "c" * 64
        context = {
            "revision": "a" * 40,
            "native_sources": {"engine": "b" * 40},
            "variant": "cpu",
            "verifiers": {p.name: sha(p) for p in (verifier, adapter)},
            "sdk": {
                "distribution": "sprezzatura",
                "version": "1",
                "wheel": wheel,
                "sha256": digest,
                "files": {f"sprezzatura/{p.name}": sha(p) for p in (init, module)},
            },
        }
        (self.root / "science.json").write_text(json.dumps(context))
        (self.root / "science.txt").write_text(
            f"./sdk/{wheel} --hash=sha256:{digest}\n"
        )

        def rejected(reason):
            result = subprocess.run(
                [prefix / "bin/python", "-IB", adapter, self.root],
                check=False,
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(reason, result.stderr)
            self.assertFalse(marker.exists())

        shadow = self.root / "sprezzatura.py"
        shadow.write_bytes(init.read_bytes())
        (site / "shadow.pth").write_text(
            f"import sys; sys.path.insert(0, {str(self.root)!r})\n"
        )
        rejected("shadowed SDK")
        shadow.unlink()
        extra = sdk / "extra.py"
        extra.write_text("")
        rejected("wrong SDK distribution")
        extra.unlink()
        module.write_text("changed")
        rejected("wrong installed SDK payload")
        module.write_text("")
        ct.write_text("changed")
        rejected("libwf_ct")
        ct.write_text(ct.name)
        env["PATH"] = os.defpath
        rejected("native executable")
        verifier.write_text("exit 0")
        rejected("verifier")


if __name__ == "__main__":
    unittest.main()
