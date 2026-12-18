import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from python.sprezzatura.verify_runtime import sha, verify


class RuntimePin(unittest.TestCase):
    def test_repacked_wheel_rejected_before_import(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            wheel = root / "sprezzatura-1-py3-none-any.whl"
            with ZipFile(wheel, "w") as archive:
                archive.writestr("sprezzatura/__init__.py", "")
            context = {
                "revision": "a" * 40,
                "native_sources": {"engine": "b" * 40},
                "variant": "cpu",
                "sdk": {
                    "version": "1",
                    "distribution": "sprezzatura",
                    "wheel": wheel.name,
                    "sha256": sha(wheel),
                },
            }
            (root / "science.json").write_text(json.dumps(context))
            with ZipFile(wheel, "a") as archive:
                archive.comment = b"repacked"
            (root / "science.txt").write_text(
                f"./sdk/{wheel.name} --hash=sha256:{sha(wheel)}\n"
            )
            with self.assertRaisesRegex(ValueError, "SDK installation pin"):
                verify(root)
