import csv
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.repo import science_inventory as audit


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
            "tests/example.cpp",
            "one case",
        ]
        self.write(self.link)
        self.helpers()

    def helpers(self, *rows):
        with (self.root / audit.HELPERS).open("w", newline="") as stream:
            csv.writer(stream).writerows([audit.HELPER_COLUMNS, *rows])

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

    def test_individual_comparisons(self):
        operation = "core.module:Public.solve"
        self.helpers(
            ["core.module", "binding", operation, "Public.solve.inner _Private.method"],
            ["core.module", "numerics", operation, "Public.solve.<lambda>"],
        )
        paths, rows = audit.inventory(self.root)
        counts = audit.summary(paths, rows)
        self.assertEqual(counts["helpers"]["roles"], {"binding": 2, "numerics": 1})
        self.assertEqual(counts["helpers"]["comparisons"], {"candidate": 3})
        self.assertEqual(counts["kinds"], {"candidate": 1, "signature": 1, "helper": 3})
        self.assertEqual(counts["public_names"], {"candidate": 1, "signature": 1})
        stream = io.StringIO()
        audit.report(rows, stream)
        row = list(csv.DictReader(io.StringIO(stream.getvalue())))[2]
        self.assertEqual(row["site"], operation + ".inner")
        self.assertEqual(row["comparison"], operation)
        self.assertEqual(row["symbol"], "")
        self.assertEqual(row["comparison_symbol"], "solve")
        self.assertEqual(row["comparison_test"], "tests/example.cpp")
        self.assertEqual(row["comparison_scope"], "one case")

    def test_distinct_same_line_lambdas_and_source_drift(self):
        self.source.write_text(
            "class Public:\n    def solve(self): return (lambda: 1), (lambda: 2)\n"
        )
        operation = "core.module:Public.solve"
        first = ["core.module", "sampling", operation, "Public.solve.<lambda>#1"]
        second = ["core.module", "geometry", operation, "Public.solve.<lambda>#2"]
        self.helpers(second, first)
        _, rows = audit.inventory(self.root)
        self.assertEqual(rows[1].line, rows[2].line)
        self.assertLess(rows[1].column, rows[2].column)
        self.assertEqual(rows[1].helper.role, "sampling")
        self.assertEqual(rows[2].helper.role, "geometry")
        self.helpers(first)
        _, rows = audit.inventory(self.root)
        self.assertEqual(rows[2].review.kind, "review")
        self.source.write_text("class Public:\n    def solve(self): return lambda: 1\n")
        with self.assertRaisesRegex(ValueError, "stale"):
            audit.inventory(self.root)

    def test_invalid_helper_map(self):
        self.source.write_text(self.source.read_text() + "def other(): pass\n")
        self.write(self.link, ["core.module", "other", "control", "", "", "", "other"])
        valid = [
            "core.module",
            "control",
            "core.module:Public.solve",
            "Public.solve.inner",
        ]
        for index, change in [
            (0, "unknown"),
            (1, "candidate"),
            (2, "core.module:other"),
            (2, "core.module:missing"),
            (2, "core.module:_Private.method"),
            (3, "*"),
            (3, ""),
            (3, "Public.solve"),
            (3, "missing"),
        ]:
            with self.subTest(index=index, change=change):
                row = valid.copy()
                row[index] = change
                self.helpers(row)
                with self.assertRaises(ValueError):
                    audit.inventory(self.root)
        self.helpers(valid, valid)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit.inventory(self.root)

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
        self.assertEqual(
            [row.site for row in rows if row.review.kind == "review"],
            [],
            "Classify each new helper in science-helpers.csv",
        )
        self.assertEqual(len({row.site for row in rows}), len(rows))
