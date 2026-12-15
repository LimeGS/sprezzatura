"""Adversarial cases for the controlled Markdown and evidence readers."""

import copy
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.repo import specs as s

SUBJECT = "The reader MUST reject duplicate keys."
PASS = "Parsing a repeated field yields a duplicate key error."
ROW = f"| DOC-001 | `guide.md` | {SUBJECT} | {PASS} | TEST | `case.py` |"
SAMPLE = f"""# Controlled data

{s.DECLARATION}

## C-DOC-001 Read the input

**Scope** Read the supplied JSON document.
**Inputs** One immutable UTF-8 buffer.
**Preconditions** Supply a complete document.
**Postconditions** Return decoded values.
**Invariants** Retain the input bytes.
**Failures** Reject duplicate fields before use.
**Effects** Allocate memory for the result.
**Implementation** `code.py`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
{ROW}
"""
PATHS = {"code.py", "guide.md", "case.py"}
PINS = {
    "environment": "linux/x86_64 CPU Python 3.12",
    "source_sha256": "a" * 64,
    "specification_sha256": "b" * 64,
    "baseline_sha256": "c" * 64,
}


def matrix(text=SAMPLE):
    m = s.Matrix(PATHS)
    m.parse("docs/specs/demo.md", text)
    return m


class Specification(unittest.TestCase):
    def test_shapes(self):
        for trigger in (
            "WHEN input arrives",
            "WHILE active",
            "WHERE enabled",
            "WHERE enabled, WHILE active, WHEN input arrives",
            "BEFORE dispatch",
            "AFTER parsing",
            "IF parsing fails, THEN",
        ):
            sentence = (
                trigger
                + (" " if trigger.endswith("THEN") else ", ")
                + "the reader MAY stop."
            )
            with self.subTest(sentence=sentence):
                self.assertEqual(s.grammar(sentence), "MAY")
        for modal in ("MUST", "MUST NOT", "SHOULD", "SHOULD NOT", "MAY"):
            self.assertEqual(s.grammar(SUBJECT.replace("MUST", modal)), modal)

    def test_bad_requirements(self):
        for old, new in (
            ("DOC-001", ""),
            ("DOC-001", "DOC-000"),
            ("DOC-001", "Doc-101"),
            ("DOC-001", "DOC-10x"),
            ("DOC-001 |", "ALT-001 |"),
            ("## C-", "## "),
            ("**Effects**", "**Failures**"),
            (s.DECLARATION, ""),
            (ROW, ""),
            ("`guide.md`", ""),
            ("`case.py`", "`absent`"),
            ("`code.py`", "`../code.py`"),
            ("TEST", "CHECK"),
            ("MUST", "SHALL"),
            ("MUST", "should"),
            ("MUST", "MUST not"),
            (PASS, ""),
            (PASS, "TBD."),
            (PASS, "____"),
            (SUBJECT, "WHEN -, the reader MUST reject negatives."),
            (PASS, "<!-- Evidence -->"),
            (PASS, "[pending]"),
            (PASS, "as expected"),
            (SUBJECT, ""),
            (SUBJECT, "WHEN input arrives, WHEN active, the reader MUST stop."),
            (SUBJECT, "The reader MUST parse and SHOULD validate."),
            (SUBJECT, "The reader MUST parse and should validate."),
            (SUBJECT, "IF input fails, the reader MUST stop."),
            (SUBJECT, "The reader MUST ."),
            (ROW, ROW + "\n" + ROW),
            ("# Controlled", "The reader MAY edit.\n# Controlled"),
        ):
            with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                matrix(
                    SAMPLE.replace(old, new)
                    if old != "MUST"
                    else SAMPLE.replace(SUBJECT, SUBJECT.replace(old, new))
                )

    def test_disguised_obligations(self):
        for old, new in (
            (PASS, "`N/A`"),
            (PASS, "The reader MUST accept duplicate keys."),
            ("Read the input", "The reader MUST parse"),
            ("DOC-001", "DOC-0000"),
            ("## C-", "```md\n## C-"),
            ("## C-", "<!--\n## C-"),
            (ROW, "\n" + ROW),
            (ROW, "    " + ROW),
            ("`case.py`", "`docs/spec-audit.md`"),
        ):
            with self.subTest(new=new), self.assertRaises(ValueError):
                m = s.Matrix(PATHS | {"docs/spec-audit.md"})
                m.parse("demo.md", SAMPLE.replace(old, new))

    def test_quoted_keywords_and_case(self):
        for word in ("MAY", "SHALL"):
            self.assertEqual(
                s.grammar("The reader MUST reject `" + word + "`."), "MUST"
            )
        second = ROW.replace("DOC-001", "DOC-002").replace(
            SUBJECT, "The reader MUST NOT accept `x`."
        )
        self.assertEqual(
            len(
                matrix(
                    SAMPLE.replace(SUBJECT, "The reader MUST accept `X`.") + second
                ).requirements
            ),
            2,
        )

    def test_cross_document_and_contradiction(self):
        for cid, rid, modal in (
            ("001", "002", "MUST"),
            ("002", "001", "MUST"),
            ("002", "002", "MUST NOT"),
        ):
            second = (
                SAMPLE.replace("C-DOC-001", "C-DOC-" + cid)
                .replace("| DOC-001", "| DOC-" + rid)
                .replace(SUBJECT, SUBJECT.replace("MUST", modal))
            )
            with self.subTest(cid=cid, rid=rid), self.assertRaises(ValueError):
                matrix().parse("another.md", second)

    def test_style_only_warns(self):
        m = matrix(
            SAMPLE.replace(
                "reject duplicate keys.", "parse quickly and reject duplicate keys."
            )
        )
        self.assertEqual(len(m.warnings), 2)
        self.assertFalse(matrix().warnings)

    def test_trace_and_unexecuted_state(self):
        traced = matrix().trace()
        self.assertEqual(set(traced["by_path"]), PATHS | {"docs/specs/demo.md"})
        row = traced["requirements"]["DOC-001"]
        self.assertEqual(
            (row["verification"], row["verification_state"], row["implementation"]),
            ("V-DOC-001", "NOT_RUN", "UNKNOWN"),
        )
        self.assertIn(row["contract"], traced["contracts"])

    def test_compare(self):
        m = matrix()
        lock = m.lock()
        m.compare(s.decode(s.encoded(lock)))
        added = matrix(SAMPLE + ROW.replace("DOC-001", "DOC-002"))
        added.compare(lock, allow_additions=True)
        with self.assertRaisesRegex(ValueError, "unregistered"):
            added.compare(lock)
        with self.assertRaisesRegex(ValueError, "removed"):
            m.compare(added.lock(), allow_additions=True)
        for old, new, error in (
            (SUBJECT, SUBJECT.replace("MUST", "MAY"), "modality"),
            (PASS, "Read the rejection log.", "changed"),
            ("UTF-8", "UTF-16", "changed"),
        ):
            with self.subTest(old=old), self.assertRaisesRegex(ValueError, error):
                matrix(SAMPLE.replace(old, new)).compare(lock, allow_additions=True)
        for bad in (
            {},
            {**lock, "contracts": {}},
            {**lock, "requirements": {"DOC-001": ["OK", "x"]}},
        ):
            with self.assertRaises(ValueError):
                m.compare(bad)
        with self.assertRaises(ValueError):
            s.Matrix(set()).lock()

    def test_json(self):
        for broken in (
            b'{"status":"PASS","status":"FAIL"}',
            b'{"r":[{"id":1,"\\u0069d":2}]}',
            b"\xff",
            b"NaN",
            b"Infinity",
            b"{}[]",
            b"0.0",
        ):
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                s.decode(broken)

    def test_links_and_snapshot(self):
        with tempfile.TemporaryDirectory() as root, patch.object(s, "ROOT", Path(root)):
            paths = {"one.md", "two.md"}
            one = Path(root, "one.md")
            one.write_text("[go](two.md#read-this)")
            two = Path(root, "two.md")
            two.write_text("# Read this\n")
            stamp = s.snapshot(paths)
            self.assertEqual(s.links(paths)["one.md"], {"two.md"})
            two.write_text("# Changed\n")
            self.assertNotEqual(stamp, s.snapshot(paths))
            with self.assertRaises(ValueError):
                s.links(paths)
            one.write_text("[bad](gone.md)")
            with self.assertRaises(ValueError):
                s.links(paths)


class Evidence(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "result.json"
        self.result = {
            **PINS,
            "requirement": "DOC-001",
            "verification": "V-DOC-001",
            "verification_state": "PASS",
            "executed": 1,
            "skipped": 0,
            "failed": 0,
            "observation": "Repeated key triggered a duplicate error.",
            "check": "case.py",
        }
        self.record = {
            "requirement": "DOC-001",
            "verification": "V-DOC-001",
            "implementation": "IMPLEMENTED",
            "verification_state": "PASS",
            "disposition": "APPLY",
            "evidence": self.path.name,
        }
        self.write()
        self.env = {
            **PINS,
            "schema": "sprezzatura-evidence-1",
            "records": [self.record],
        }
        self.matrix = matrix()

    def write(self, **fields):
        raw = s.encoded({**self.result, **fields})
        self.path.write_bytes(raw)
        self.record["sha256"] = s.digest(raw)

    def validate(self, envelope=None, expected=PINS, current=PINS):
        return s.evidence(
            s.encoded(self.env if envelope is None else envelope),
            self.root,
            self.matrix,
            current,
            expected,
        )

    def bad(self, **fields):
        with self.subTest(fields=fields), self.assertRaises((ValueError, OSError)):
            self.validate({**self.env, "records": [{**self.record, **fields}]})

    def test_verified_and_failed(self):
        self.assertEqual(self.validate()["DOC-001"]["verification_state"], "PASS")
        self.record["verification_state"] = "FAIL"
        self.write(failed=1, verification_state="FAIL")
        self.assertEqual(self.validate()["DOC-001"]["verification_state"], "FAIL")

    def test_malformed(self):
        for bad in (
            [],
            {},
            [None],
            [self.record, copy.deepcopy(self.record)],
            [{"requirement": []}],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.validate({**self.env, "records": bad})
        for key in self.record:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate(
                    {
                        **self.env,
                        "records": [{k: v for k, v in self.record.items() if k != key}],
                    }
                )
        for key, wrong in (
            ("verification_state", "SKIPPED"),
            ("implementation", "NOT_STARTED"),
            ("implementation", "UNKNOWN"),
            ("implementation", "ready"),
            ("verification", "V-DOC-002"),
            ("requirement", "DOC-002"),
            ("disposition", None),
            ("sha256", "0" * 64),
            ("sha256", "wrong"),
            ("extra", "x"),
        ):
            self.bad(**{key: wrong})

    def test_independent_identity(self):
        for key in PINS:
            wrong = {**PINS, key: "d" * 64}
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate(expected=wrong)
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate({**self.env, **wrong})
            if key != "environment":
                with self.assertRaises(ValueError):
                    self.validate(expected=wrong, envelope={**self.env, **wrong})
            self.write(**wrong)
            self.bad()

    def test_data_stays_inert(self):
        marker = self.root / "injected"
        literal = f"Measured output: $(touch {marker})"
        with (
            patch("subprocess.run", side_effect=AssertionError("unexpected command")),
            patch("subprocess.Popen", side_effect=AssertionError("unexpected command")),
        ):
            self.write(observation=literal)
            self.assertEqual(self.validate()["DOC-001"]["verification_state"], "PASS")
            matrix(SAMPLE.replace(PASS, literal))
        self.assertFalse(marker.exists())

    def test_observations(self):
        for key, wrong in (
            ("requirement", "DOC-002"),
            ("verification", "V-DOC-002"),
            ("verification_state", "FAIL"),
            ("observation", "ok"),
            ("observation", "**PASS**"),
            ("observation", "No tests ran."),
            ("observation", "SKIPPED"),
            ("observation", "NOT_RUN"),
            ("observation", "TODO"),
            ("observation", ""),
            ("check", "code.py"),
            ("executed", 0),
            ("executed", True),
            ("skipped", 1),
            ("failed", 1),
            ("failed", -1),
        ):
            self.write(**{key: wrong})
            self.bad()
        self.write()
        self.path.write_bytes(b"{}")
        self.bad()
        self.path.unlink()
        self.bad()

    def test_paths(self):
        for name in (
            "../result.json",
            "./result.json",
            "/result.json",
            "file://result.json",
            "C:\\result.json",
            "a//result.json",
            "%2E%2E/result.json",
            "",
            None,
        ):
            self.bad(evidence=name)
        (self.root / "link.json").symlink_to(self.path)
        self.bad(evidence="link.json")
        (self.root / "dir").symlink_to(self.root, target_is_directory=True)
        self.bad(evidence="dir/result.json")
        os.link(self.path, self.root / "hard.json")
        self.bad(evidence="hard.json")

    def test_dispositions(self):
        self.matrix = matrix(
            SAMPLE
            + ROW.replace("DOC-001", "DOC-002").replace("MUST", "SHOULD")
            + "\n"
            + ROW.replace("DOC-001", "DOC-003").replace("MUST", "MAY")
        )

        def skipped(number, how, why):
            return {
                "requirement": "DOC-" + number,
                "verification": "V-DOC-" + number,
                "implementation": "UNKNOWN",
                "verification_state": "NOT_RUN",
                "disposition": how,
                "reason": why,
            }

        dev = skipped(
            "002", "DEVIATE", "Test host unavailable. Impact: Check remains open."
        )
        omit = skipped("003", "OMIT", "Feature disabled for this run.")

        def check(*extra):
            return self.validate({**self.env, "records": [self.record, *extra]})

        self.assertEqual(len(check(dev, omit)), 3)
        for rec in (
            {**dev, "reason": ""},
            {**dev, "reason": "Unavailable"},
            {**dev, "reason": "Rationale Impact: TBD"},
            {**omit, "disposition": "DEVIATE"},
            {**dev, "disposition": "OMIT"},
        ):
            with self.subTest(rec=rec), self.assertRaises(ValueError):
                check(rec)
        for records in (
            [omit, dev],
            [skipped("001", "OMIT", "Hardware absent.")],
            [skipped("001", "DEVIATE", dev["reason"])],
        ):
            with self.assertRaises(ValueError):
                self.validate({**self.env, "records": records})
        self.assertEqual(
            len(
                self.validate(
                    {
                        **self.env,
                        "records": [skipped("001", "APPLY", "No run recorded.")],
                    }
                )
            ),
            1,
        )
