import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from tools.qualification.release_inputs import assemble


class Release(unittest.TestCase):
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
