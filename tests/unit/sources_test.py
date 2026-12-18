import py_compile
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.repo.sources import (
    IMPORT,
    MAP,
    core_blobs,
    core_python,
    core_tree,
    export_core_reference,
    export_core_src,
    inventory,
    rows,
    verify_core_reference,
    verify_core_src,
)


class Records(unittest.TestCase):
    def test_nul_records(self):
        self.assertEqual(
            list(rows(b"100755 blob abc   34\ta b\tline\n.py\0")),
            [("a b\tline\n.py", "100755", "blob", "abc", 34)],
        )

    def test_refuses_external_entries(self):
        for item in (
            b"160000 commit abc -\tsub",
            b"120000 blob abc 3\tlink",
            b"100644 blob abc 2\t../x",
        ):
            with self.assertRaises(ValueError):
                list(rows(item))


class ImportedHistory(unittest.TestCase):
    def test_missing_archived_blob_rolls_back_only_new_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            core = Path(tmp)
            untouched = core / "LICENSE"
            untouched.write_bytes(b"retained")

            def read(files, root):
                for name, data in core_blobs(files, root):
                    if name == "tools/verify.py":
                        raise OSError("missing blob")
                    yield name, data

            with (
                patch("tools.repo.sources.core_blobs", side_effect=read),
                self.assertRaisesRegex(OSError, "missing blob"),
            ):
                export_core_reference(core)
            self.assertEqual(list(core.rglob("*.py")), [])
            self.assertEqual(untouched.read_bytes(), b"retained")

    def test_absent_core_does_not_require_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(verify_core_reference(root / "components/core", root))

    def test_stale_cache_prevents_restore_before_any_writes(self):
        for directory in ("tests", "tests/extra"):
            with (
                self.subTest(directory=directory),
                tempfile.TemporaryDirectory() as tmp,
            ):
                core = Path(tmp)
                cache = core / directory / "__pycache__"
                cache.mkdir(parents=True)
                (cache / "leftover.pyc").touch()
                with self.assertRaisesRegex(ValueError, "stale Core cache"):
                    export_core_reference(core)
                self.assertEqual(list(core.rglob("*.py")), [])

    def test_obstructed_parent_leaves_no_partial_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            core = Path(tmp)
            obstruction = core / "lean-verification/scripts"
            obstruction.parent.mkdir()
            obstruction.write_bytes(b"local file")
            with self.assertRaisesRegex(ValueError, "obstructed"):
                export_core_reference(core)
            self.assertEqual(list(core.rglob("*.py")), [])
            self.assertEqual(obstruction.read_bytes(), b"local file")
            obstruction.unlink()
            directory = core / "tools/verify.py"
            directory.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "obstructed"):
                export_core_reference(core)
            self.assertEqual(list(core.rglob("*.py")), [directory])
            directory.rmdir()
            export_core_reference(core)
            self.assertEqual(len(list(core.rglob("*.py"))), 145)

    def test_auxiliary_code_cannot_shadow_restored_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            core = Path(tmp)
            export_core_reference(core)
            extra = core / "tests/extra/test_unreviewed.py"
            extra.parent.mkdir()
            extra.touch()
            with self.assertRaisesRegex(ValueError, "test_unreviewed.py"):
                verify_core_reference(core)
            extra.unlink()
            source = core / "tests/test_block_coarse.py"
            data = source.read_bytes()
            source.write_text("modified = True")
            py_compile.compile(
                str(source),
                cfile=str(
                    source.parent
                    / f"__pycache__/{source.stem}.{sys.implementation.cache_tag}.pyc"
                ),
                invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH,
                doraise=True,
            )
            source.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "unverified bytecode"):
                export_core_reference(core)

    def test_complete_reference_restores_checks_and_executable_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            core = Path(tmp)
            self.assertFalse(verify_core_reference(core))
            export_core_reference(core)
            self.assertTrue(verify_core_reference(core))
            self.assertEqual(len(core_python()), 145)
            self.assertEqual(len(list(core.rglob("*.py"))), 145)
            verifier = core / "tools/verify.py"
            self.assertTrue(verifier.stat().st_mode & 0o111)
            for mode in (0o644, 0o655, 0o4755):
                verifier.chmod(mode)
                for operation in (verify_core_reference, export_core_reference):
                    with self.assertRaisesRegex(ValueError, "mode"):
                        operation(core)
                    self.assertEqual(verifier.stat().st_mode & 0o7777, mode)
            verifier.chmod(0o755)
            self.assertTrue(verify_core_reference(core))
            module = core / "src/field_solver.py"
            module.chmod(0o600)
            with self.assertRaisesRegex(ValueError, "mode"):
                verify_core_reference(core)
            module.chmod(0o644)
            (core / "tests/conftest.py").unlink()
            with self.assertRaisesRegex(ValueError, "partial"):
                export_core_reference(core)

    def test_reference_rejects_replaced_test_and_symlinked_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            core = Path(tmp)
            link = core / "lean-verification"
            link.symlink_to(core)
            with self.assertRaisesRegex(ValueError, "symlink"):
                export_core_reference(core)
            self.assertFalse((core / "src").exists())
            link.unlink()
            export_core_reference(core)
            test = core / "tests/conftest.py"
            test.write_bytes(b"local edit")
            with self.assertRaisesRegex(ValueError, "content"):
                export_core_reference(core)
            self.assertEqual(test.read_bytes(), b"local edit")

    def test_cached_bytecode_cannot_override_pinned_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            export_core_src(src)
            module = src / "field_solver.py"
            original = module.read_bytes()
            cache = src / f"__pycache__/field_solver.{sys.implementation.cache_tag}.pyc"
            py_compile.compile(
                str(module),
                cfile=str(cache),
                doraise=True,
                invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP,
            )
            self.assertTrue(verify_core_src(src))
            export_core_src(src)
            module.write_text("marker = True")
            py_compile.compile(
                str(module),
                cfile=str(cache),
                invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH,
                doraise=True,
            )
            module.write_bytes(original)
            for operation in (verify_core_src, export_core_src):
                with self.assertRaisesRegex(ValueError, "__pycache__"):
                    operation(src)

    def test_archived_core_is_complete_and_never_overwrites_changes(self):
        self.assertEqual(core_tree(), IMPORT["active_trees"]["core"])
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            export_core_src(src)
            self.assertEqual(len(list(src.glob("*.py"))), 39)
            module = src / "field_solver.py"
            original = module.read_bytes()
            (src / "winding_field.egg-info").mkdir()
            export_core_src(src)
            self.assertEqual(module.read_bytes(), original)
            module.write_bytes(b"local edits")
            with self.assertRaisesRegex(ValueError, "content"):
                export_core_src(src)
            self.assertEqual(module.read_bytes(), b"local edits")

    def test_core_reference_rejects_extra_modules_and_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            export_core_src(src)
            extra = src / "extra.py"
            extra.touch()
            with self.assertRaises(ValueError):
                export_core_src(src)
            extra.unlink()
            module = src / "field_solver.py"
            module.unlink()
            with self.assertRaises(ValueError):
                export_core_src(src)
            self.assertFalse(module.exists())
            link = Path(tmp) / "link"
            link.symlink_to(src)
            with self.assertRaises(ValueError):
                export_core_src(link)

    def test_import_survives_commit_rewrite(self):
        with patch.dict(IMPORT, snapshot="0" * 40):
            content, counts = inventory()
        self.assertEqual(content.encode(), MAP.read_bytes())
        self.assertEqual(counts, {"core": 202, "cli": 527, "studio": 391})

    def test_current_tree_cannot_replace_the_import(self):
        with (
            patch.dict(IMPORT, snapshot_tree="HEAD"),
            self.assertRaisesRegex(ValueError, "unreviewed delta|tree "),
        ):
            inventory()
