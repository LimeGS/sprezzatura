import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from tools.qualification.release_inputs import assemble


class Release(unittest.TestCase):
    def test_default_pins_do_not_include_core(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            index = {}
            for name in ("sdk", "studio"):
                (out / name).mkdir()
                (out / name / "test.whl").write_bytes(name.encode())
                index[name] = {
                    "artifacts": {
                        "test.whl": {
                            "sha256": hashlib.sha256(name.encode()).hexdigest()
                        }
                    }
                }
            (out / "packages.json").write_text(json.dumps(index))
            assemble(out)
            self.assertFalse((out / "reference.txt").exists())
            for group in ("science", "control"):
                self.assertNotIn("core", (out / f"{group}.txt").read_text())

    def test_wheel_substitution_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            (out / "core").mkdir()
            (out / "core/test.whl").write_bytes(b"other-core")
            receipt = {
                "core": {
                    "artifacts": {
                        "test.whl": {"sha256": hashlib.sha256(b"core").hexdigest()}
                    }
                }
            }
            (out / "packages.json").write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "core wheel hash mismatch"):
                assemble(out)
            self.assertFalse((out / "science.txt").exists())
