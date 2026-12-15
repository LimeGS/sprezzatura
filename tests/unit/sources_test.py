import unittest
from unittest.mock import patch

from tools.repo.sources import IMPORT, MAP, inventory, rows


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
