"""Unit tests for studio/tools/generate_env_reference.py."""

from __future__ import annotations

import importlib.util
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

STUDIO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = STUDIO_ROOT / "tools" / "generate_env_reference.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("generate_env_reference", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class EnvReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gen = _load_module()

    def test_check_passes_on_clean_tree(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = self.gen.main(["--check"])
        self.assertEqual(code, 0, msg=stderr.getvalue())
        self.assertIn("up to date", stdout.getvalue())

    def test_detects_undocumented_studio_env_read(self) -> None:
        fields, _ = self.gen.parse_settings()
        scanned = self.gen.scan_studio_env_reads()
        scanned["STUDIO_DUMMY_VAR"] = [("services/worker/studio_worker/main.py", 999, None)]
        errors = self.gen.validate_inventory(fields, scanned)
        self.assertTrue(any("STUDIO_DUMMY_VAR" in err for err in errors), msg=errors)

    def test_detects_removed_non_pydantic_variable(self) -> None:
        fields, _ = self.gen.parse_settings()
        scanned = self.gen.scan_studio_env_reads()
        scanned.pop("STUDIO_PREVIEW_ROOTS", None)
        errors = self.gen.validate_inventory(fields, scanned)
        self.assertTrue(any("STUDIO_PREVIEW_ROOTS" in err for err in errors), msg=errors)

    def test_detects_changed_settings_default_with_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_settings = Path(tmp) / "settings.py"
            original = self.gen.SETTINGS_PATH.read_text(encoding="utf-8")
            mutated = original.replace('log_level: str = "INFO"', 'log_level: str = "DEBUG"', 1)
            self.assertNotEqual(original, mutated)
            fake_settings.write_text(mutated, encoding="utf-8")

            stderr = io.StringIO()
            with mock.patch.object(self.gen, "SETTINGS_PATH", fake_settings), redirect_stderr(stderr):
                code = self.gen.main(["--check"])
            self.assertEqual(code, 1)
            output = stderr.getvalue()
            self.assertIn("stale environment reference", output)
            self.assertIn("STUDIO_LOG_LEVEL", output)
            self.assertIn("DEBUG", output)

    def test_detects_undocumented_settings_field(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_settings = Path(tmp) / "settings.py"
            original = self.gen.SETTINGS_PATH.read_text(encoding="utf-8")
            mutated = original.replace(
                'log_level: str = "INFO"',
                'log_level: str = "INFO"\n    dummy_setting: str = "x"',
                1,
            )
            fake_settings.write_text(mutated, encoding="utf-8")
            fields, _ = self.gen.parse_settings(fake_settings)
            errors = self.gen.validate_inventory(fields, self.gen.scan_studio_env_reads())
            self.assertTrue(any("STUDIO_DUMMY_SETTING" in err for err in errors), msg=errors)

    def test_docs_contain_required_entries_and_no_phantom_science_vars(self) -> None:
        env_doc = (STUDIO_ROOT / "docs" / "ENVIRONMENT.md").read_text(encoding="utf-8")
        for expected in (
            "`STUDIO_NATIVE_ONLY`",
            "`STUDIO_ENGINE_SHA256`",
            "`STUDIO_PREVIEW_ROOTS`",
            "`STUDIO_WORKER_CONTAINER_NETWORK`",
            "`none` for native jobs, `host` for non-native jobs",
            "`STUDIO_WORKER_CONTAINER_GPUS`",
            "unset (`--gpus` omitted)",
        ):
            self.assertIn(expected, env_doc)

        for doc_rel in ("docs/RUNBOOK.md", "docs/wiki/Configuration.md"):
            text = (STUDIO_ROOT / doc_rel).read_text(encoding="utf-8")
            for phantom in ("STUDIO_SCIENCE_IMAGE", "STUDIO_SCIENCE_GPUS", "STUDIO_SCIENCE_MOUNTS"):
                self.assertNotIn(phantom, text, msg=f"phantom variable {phantom} found in {doc_rel}")


if __name__ == "__main__":
    unittest.main()
