import csv
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tools import science_inventory as audit


class ScienceInventoryTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for prefix in audit.SOURCES.values():
            (self.root / prefix).mkdir(parents=True)
        self.source = self.root / audit.SOURCES["core"] / "module.py"
        self.source.write_text(
            """raise RuntimeError("never import this file")
class Public:
    @typing.overload
    def solve(self): ...
    async def solve(self):
        def inner():
            return lib.wf_outer_v2()
        return lambda: "wf_nested_v1"
class _Private:
    def method(self): return lib.wf_secret_v1()
"""
        )
        self.header = self.root / "engine/include/wf/example.hpp"
        self.header.parent.mkdir(parents=True)
        self.header.write_text("void solve();")
        self.test = self.root / "tests/example.cpp"
        self.test.parent.mkdir()
        self.test.touch()
        (self.root / audit.MAP).parent.mkdir(parents=True)
        self.link = [
            "core.module",
            "Public.solve",
            "candidate",
            "example.hpp",
            "solve",
            "example.cpp",
            "one case",
        ]
        self.write(self.link)

    def write(self, *rows):
        with (self.root / audit.MAP).open("w", newline="") as stream:
            csv.writer(stream).writerows([audit.COLUMNS, *rows])

    def test_lexical_ownership(self):
        paths, rows = audit.inventory(self.root)
        self.assertEqual(
            [r.form for r in rows], ["overload", "async", "def", "lambda", "def"]
        )
        self.assertEqual(
            [r.review.kind for r in rows],
            ["signature", "candidate", "review", "review", "review"],
        )
        self.assertEqual(
            [r.abi_references for r in rows],
            ["", "", "wf_outer_v2", "wf_nested_v1", "wf_secret_v1"],
        )
        self.assertEqual(
            [r.visibility for r in rows],
            ["public-name", "public-name", "nested", "internal", "internal"],
        )
        self.assertEqual(
            audit.summary(paths, rows), audit.summary(*audit.inventory(self.root))
        )
        self.assertEqual(
            audit.summary(paths, rows)["unclassified"]["core"],
            {"definitions": 3, "public_names": 0},
        )
        stream = io.StringIO()
        audit.report(rows, stream)
        self.assertEqual(
            list(csv.DictReader(stream.getvalue().splitlines()))[3]["definition"],
            "Public.solve.<lambda>",
        )

    def test_broken_links(self):
        for change in ["Public.unknown", "*"]:
            self.write([self.link[0], change, *self.link[2:]])
            with self.assertRaises(ValueError):
                audit.inventory(self.root)
        self.write(self.link, self.link)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit.inventory(self.root)
        self.write(self.link)
        self.test.unlink()
        with self.assertRaisesRegex(ValueError, "missing test"):
            audit.inventory(self.root)
        self.header.write_text("// void solve();")
        with self.assertRaisesRegex(ValueError, "missing declaration"):
            audit.inventory(self.root)

    def test_repository(self):
        _, rows = audit.inventory(audit.ROOT)
        solver = [
            r
            for r in rows
            if r.source.endswith("/field_solver.py")
            and r.definition == "solve_field"
            and r.form != "overload"
        ]
        self.assertEqual([r.review.symbol for r in solver], ["wf_field_solve_v1"])
        unclassified = [
            (row.source, row.line, row.definition)
            for row in rows
            if row.visibility == "public-name" and row.review.kind == "review"
        ]
        self.assertEqual(unclassified, [], "Review new public names in science-map.csv")
