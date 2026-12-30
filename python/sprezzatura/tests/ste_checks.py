"""Offline regression cases. The two CI jobs also parse the pinned PDF."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs_tools"))
import ste_audit as audit
import ste_dictionary as book


class LanguageChecks(unittest.TestCase):
    def test_source(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.pdf"
            path.write_bytes(b"%PDF-1.7")
            with self.assertRaises(ValueError):
                book.source_bytes(path)
            with (
                patch("urllib.request.urlopen", side_effect=TimeoutError),
                self.assertRaises(TimeoutError),
            ):
                book.source_bytes(path.with_name("absent.pdf"))
        with self.assertRaises(ValueError):
            book.column([(149, "")])
        with self.assertRaises(ValueError):
            book.entries([(160, "bad format")])

    def test_entries(self):
        rows = book.entries(
            book.column(
                [
                    (
                        150,
                        "(part of speech)   Column\nTRY (v),   Text\nTRIES,\nTRIED\ntry (n)\nTRIANGLE\n(n)\nONE TWO (adj)\n",
                    )
                ]
            )
        )
        lex = audit.Lexicon(rows)
        self.assertEqual(
            [(w, s) for w, s, _ in lex.lookup("Try tried tries triangles one two new")],
            [
                ("try", "mixed"),
                ("tried", "listed"),
                ("tries", "mixed"),
                ("triangles", "listed"),
                ("one two", "listed"),
                ("new", "unlisted"),
            ],
        )
        self.assertEqual([w for w, _, _ in lex.lookup("One. Two")], ["one", "two"])
        self.assertTrue(lex.noun_group("The volume scan image mask."))
        self.assertFalse(lex.noun_group("The mask for the scan image."))

    def test_markup(self):
        blocks = list(
            audit.blocks(
                "1. Examine [the result](here.md).\n   Save \x60foo;bar\x60.\n\n~~~sh\nx; y\n~~~\n\n| CT | Don't go. |\n\n![Scan](x.svg)"
            )
        )
        self.assertEqual(
            blocks,
            [
                (1, "step", "Examine the result. Save 0 ."),
                (8, "table", "CT"),
                (8, "table", "Don't go."),
                (10, "text", "Scan"),
            ],
        )
        self.assertEqual(list(audit.grammar(*blocks[0][1:])), [])
        self.assertEqual(
            list(
                audit.counts("Give “two words” (a small test) to 1.5 mm high-speed CT.")
            ),
            [3, 7],
        )

    def test_markup_failures(self):
        with self.assertRaises(ValueError):
            list(audit.blocks("~~~sh\nunclosed"))
        self.assertEqual(
            list(audit.blocks("| Only | \x60--flags x|y;z\x60 |")),
            [(1, "table", "Only"), (1, "table", "0")],
        )
        self.assertEqual(
            list(audit.blocks("$$\nx+y\n$$\nText.")), [(4, "text", "Text.")]
        )

    def test_review_record(self):
        rows = book.entries(
            [(150, "STOP (v)"), (151, "re- (prefix)"), (152, "AS ... AS (conj)")]
        )
        lex = audit.Lexicon(rows)
        self.assertIn(
            ("re-check", "other", "-prefix@151"), list(lex.lookup("Re-check."))
        )
        self.assertEqual(
            [item[0] for item in lex.lookup("As flat as")],
            ["as ... as", "as", "flat", "as"],
        )
        self.assertEqual(list(audit.counts("Add 1,000,000 samples.")), [3])
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("sys.stdout"),
            patch("sys.stderr"),
        ):
            root = Path(folder)
            baseline = root / "expected.json"
            baseline.write_text("{}")
            for example, expected in [
                ("Stop.", 0),
                ("Stop; restart.", 1),
                ("Stop; restart.", 0),
                ("Stop.", 1),
            ]:
                with patch.object(
                    audit, "documents", return_value=iter([("one.md", example)])
                ):
                    self.assertEqual(audit.check(rows, root, baseline), expected)
                baseline.write_bytes((root / "candidate.json").read_bytes())

    def test_limits(self):
        for kind, limit, rule in [("step", 20, "5.1"), ("text", 25, "6.3")]:
            self.assertEqual(list(audit.grammar(kind, "a " * limit)), [])
            self.assertIn(rule, dict(audit.grammar(kind, "a " * (limit + 1))))
        self.assertNotIn("6.6", dict(audit.grammar("text", "One. " * 6)))
        self.assertIn("6.6", dict(audit.grammar("text", "One. " * 7)))

    def test_rules(self):
        for rule, sentence in {
            "1.2": "Check the file.",
            "4.2": "Don’t stop.",
            "8.1": "Stop; wait.",
            "3.4": "It has been checked.",
            "5.2": "Stop and wait.",
            "5.4": "Stop if it fails.",
            "5.5": "Note: Stop.",
            "3.5": "It is moving.",
            "3.6": "It was completed.",
            "7.3": "Caution: Stop.",
            "9.3": "Look up the value.",
            "1.14": "Check the colour.",
            "4.5": "Open file.",
            "1.3": "Follow the procedure.",
        }.items():
            with self.subTest(rule=rule):
                self.assertIn(rule, dict(audit.grammar("text", sentence)))

    def test_increases(self):
        old = {"a": {"o word": 1, "u term": 2}}
        self.assertEqual(audit.increases({"a": {"u term": 1}}, old), {})
        self.assertEqual(
            audit.increases({"a": {"u term": 3}, "b": {"o word": 1}}, old),
            {"a": {"u term": 1}, "b": {"o word": 1}},
        )


if __name__ == "__main__":
    unittest.main()
