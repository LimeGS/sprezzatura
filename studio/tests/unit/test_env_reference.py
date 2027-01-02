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

    def test_detects_drifted_launcher_or_fallback(self) -> None:
        launcher_rel = Path("services/worker/studio_worker/launcher.py")
        original = (STUDIO_ROOT / launcher_rel).read_text(encoding="utf-8")
        mutated = original.replace(
            'env.get("STUDIO_WORKER_CONTAINER_NETWORK") or "none"',
            'env.get("STUDIO_WORKER_CONTAINER_NETWORK") or "host"',
            1,
        )
        self.assertNotEqual(original, mutated)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_studio = Path(tmp) / "studio"
            target = tmp_studio / launcher_rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(mutated, encoding="utf-8")

            fields, _ = self.gen.parse_settings()
            scanned = self.gen.scan_studio_env_reads()
            drifted_reads = self.gen.scan_studio_env_reads(studio_root=tmp_studio, repo_root=Path(tmp))
            scanned["STUDIO_WORKER_CONTAINER_NETWORK"] = drifted_reads["STUDIO_WORKER_CONTAINER_NETWORK"]
            errors = self.gen.validate_inventory(fields, scanned)
            self.assertTrue(
                any("STUDIO_WORKER_CONTAINER_NETWORK" in err and "host" in err for err in errors),
                msg=errors,
            )

    def test_detects_drifted_compose_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            compose = Path(tmp) / "docker-compose.yml"
            compose.write_text(
                'services:\n  web:\n    ports:\n      - published: "${STUDIO_WEB_PORT:-9090}"\n',
                encoding="utf-8",
            )
            fields, _ = self.gen.parse_settings()
            scanned = self.gen.scan_studio_env_reads()
            scanned["STUDIO_WEB_PORT"] = self.gen.scan_compose_env_reads(compose)["STUDIO_WEB_PORT"]
            errors = self.gen.validate_inventory(fields, scanned)
            self.assertTrue(
                any("STUDIO_WEB_PORT" in err and "9090" in err for err in errors),
                msg=errors,
            )

    def test_detects_undocumented_var_in_compose_shell_and_cpp(self) -> None:
        fields, _ = self.gen.parse_settings()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            compose = root / "docker-compose.yml"
            compose.write_text(
                "# ${STUDIO_COMMENT_ONLY:-1}\n"
                "services:\n"
                "  api:\n"
                "    environment:\n"
                "      SPREZZATURA_LOG_LEVEL: ${SPREZZATURA_LOG_LEVEL:-INFO}\n"
                "      STUDIO_TEST_ENGINE: ${STUDIO_TEST_ENGINE:-/tmp/engine}\n"
                "      X: ${STUDIO_UNDOCUMENTED_COMPOSE:-1}\n",
                encoding="utf-8",
            )
            compose_reads = self.gen.scan_compose_env_reads(compose, "docker-compose.yml")
            self.assertNotIn("STUDIO_COMMENT_ONLY", compose_reads)
            self.assertNotIn("SPREZZATURA_LOG_LEVEL", compose_reads)
            scanned = self.gen.scan_studio_env_reads()
            self.gen._merge_reads(scanned, compose_reads)
            errors = self.gen.validate_inventory(fields, scanned)
            self.assertTrue(any("STUDIO_UNDOCUMENTED_COMPOSE" in err for err in errors), msg=errors)
            self.assertFalse(any("STUDIO_TEST_ENGINE" in err for err in errors), msg=errors)

            for script_rel, var_name in (
                ("tools/install.sh", "STUDIO_UNDOCUMENTED_INSTALL"),
                ("tools/local_stack.sh", "STUDIO_UNDOCUMENTED_STACK"),
            ):
                script = root / Path(script_rel).name
                script.write_text(
                    "#!/usr/bin/env bash\n"
                    "# STUDIO_COMMENT_ONLY\n"
                    'export WF_OTHER="${WF_OTHER:-1}"\n'
                    'export SPREZZATURA_OTHER="${SPREZZATURA_OTHER:-1}"\n'
                    f'export {var_name}="${{{var_name}:-fallback}}"\n',
                    encoding="utf-8",
                )
                shell_reads = self.gen.scan_shell_env_reads(script, script_rel)
                self.assertNotIn("STUDIO_COMMENT_ONLY", shell_reads)
                self.assertNotIn("WF_OTHER", shell_reads)
                self.assertNotIn("SPREZZATURA_OTHER", shell_reads)
                self.assertEqual(shell_reads[var_name][0][2], "fallback")
                scanned = self.gen.scan_studio_env_reads()
                self.gen._merge_reads(scanned, shell_reads)
                errors = self.gen.validate_inventory(fields, scanned)
                self.assertTrue(any(var_name in err for err in errors), msg=errors)

            worker_cpp = root / "worker.cpp"
            worker_cpp.write_text(
                '// const auto* ignored = std::getenv("STUDIO_COMMENT_ONLY");\n'
                '/* const auto* block_ignored = std::getenv("STUDIO_BLOCK_COMMENT"); */\n'
                'const auto* wf = std::getenv("WF_SLIM_LIBRARY");\n'
                'const auto* sp = std::getenv("SPREZZATURA_PROVIDER");\n'
                'const auto* extra = std::getenv("STUDIO_UNDOCUMENTED_CPP");\n',
                encoding="utf-8",
            )
            cpp_reads = self.gen.scan_cpp_env_reads(worker_cpp, "apps/native/worker.cpp")
            self.assertNotIn("STUDIO_COMMENT_ONLY", cpp_reads)
            self.assertNotIn("STUDIO_BLOCK_COMMENT", cpp_reads)
            self.assertNotIn("WF_SLIM_LIBRARY", cpp_reads)
            self.assertNotIn("SPREZZATURA_PROVIDER", cpp_reads)
            scanned = self.gen.scan_studio_env_reads()
            self.gen._merge_reads(scanned, cpp_reads)
            errors = self.gen.validate_inventory(fields, scanned)
            self.assertTrue(any("STUDIO_UNDOCUMENTED_CPP" in err for err in errors), msg=errors)

    def test_docs_contain_required_entries_and_no_phantom_science_vars(self) -> None:
        env_doc = (STUDIO_ROOT / "docs" / "ENVIRONMENT.md").read_text(encoding="utf-8")
        for expected in (
            "`STUDIO_NATIVE_ONLY`",
            "`STUDIO_ENGINE_SHA256`",
            "`STUDIO_PREVIEW_ROOTS`",
            "`STUDIO_WORKER_CONTAINER_NETWORK`",
            "| `STUDIO_WORKER_CONTAINER_NETWORK` | `str` | `none` |",
            "Both native and non-native jobs default to `none` when unset",
            "`STUDIO_WORKER_CONTAINER_GPUS`",
            "unset (`--gpus` omitted)",
            "`STUDIO_HOST_DATA_ROOT`",
            "`/srv/winding-field-studio/data`",
            "`STUDIO_WEB_PORT`",
            "`8080`",
            "`STUDIO_ENGINE_BIN`",
            "`<repo>/build/studio/sprezzatura`",
            "`STUDIO_ENGINE_CHECKPOINTS`",
            "JSON array of lowercase 64-hex SHA-256 strings",
        ):
            self.assertIn(expected, env_doc)

        for stale in ("`host` for non-native jobs", "fall back to `host`"):
            self.assertNotIn(stale, env_doc)

        for doc_rel in ("docs/RUNBOOK.md", "docs/wiki/Configuration.md"):
            text = (STUDIO_ROOT / doc_rel).read_text(encoding="utf-8")
            self.assertNotIn("fall back to `host`", text, msg=f"stale host fallback found in {doc_rel}")
            for phantom in ("STUDIO_SCIENCE_IMAGE", "STUDIO_SCIENCE_GPUS", "STUDIO_SCIENCE_MOUNTS"):
                self.assertNotIn(phantom, text, msg=f"phantom variable {phantom} found in {doc_rel}")


if __name__ == "__main__":
    unittest.main()
