import unittest

from tools.repo.catalog import python_index, web_index


class InventoryTests(unittest.TestCase):
    def test_python_imports_and_calls(self):
        index = python_index(
            b"import torch as t\nfrom .foo import bar\nasync def test_case():\n import yaml\n subprocess.run(['demo'])\n importlib.import_module('lazy')\n"
        )
        self.assertEqual(
            index["imports"],
            [
                [1, "torch", "", "module"],
                [2, ".foo", "bar", "module"],
                [4, "yaml", "", "nested"],
            ],
        )
        self.assertEqual(
            index["calls"],
            [
                [5, "subprocess.run", "['demo']"],
                [6, "importlib.import_module", "'lazy'"],
            ],
        )
        self.assertEqual(index["tests"], [[3, "test_case"]])
        self.assertEqual(index["public"], [[3, "test_case", "AsyncFunctionDef"]])

    def test_web(self):
        index = web_index(
            'import { Slot } from "radix-ui"\nexport function Widget() {}\ntest("widget test", () => import("@a/b"))'
        )
        self.assertEqual(
            index,
            {
                "imports": ["@a/b", "radix-ui"],
                "exports": ["Widget"],
                "tests": ["widget test"],
            },
        )

    def test_syntax_errors_not_hidden(self):
        with self.assertRaises(SyntaxError):
            python_index(b"def bad")


class InventoryDriftTests(unittest.TestCase):
    def test_changed_snapshot_rejected_without_replacement(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from tools.repo import catalog

        with tempfile.TemporaryDirectory() as tmp:
            table = Path(tmp) / "records/inventory/dependencies.csv"
            with (
                patch.object(catalog, "ROOT", Path(tmp)),
                patch.object(catalog, "render", return_value=(b"{}", b"sample", {})),
                patch("builtins.print"),
            ):
                with patch("sys.argv", ["catalog"]):
                    self.assertEqual(catalog.main(), 0)
                with patch("sys.argv", ["catalog", "--check"]):
                    self.assertEqual(catalog.main(), 0)
                    table.write_bytes(b"changed")
                    self.assertEqual(catalog.main(), 1)
                    self.assertEqual(table.read_bytes(), b"changed")
