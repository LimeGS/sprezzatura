import unittest

from tools.sources import rows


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
