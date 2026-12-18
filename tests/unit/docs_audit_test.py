"""Regression cases for operational documentation."""

import tempfile
import unittest
from pathlib import Path

from tools.repo import docs_audit as audit


class DocumentationTest(unittest.TestCase):
    def test_commands(self) -> None:
        self.assertFalse(audit.examples("```sh\nsprezzatura demo --output out\n```"))
        for line in (
            "sprezzatura atlas --output bad",
            '"$exe" scroll missing',
            "build/cpp/sprezzatura demo \\\n  --removed value",
            "python3.12 tools/missing.py",
            "python -I python/sprezzatura/tests/missing.py",
            "sprezzatura-ai run",
            "bin/sprezzatura-obsolete run",
            "providers/pytorch/smoke.py",
        ):
            with self.subTest(line=line):
                self.assertTrue(audit.examples(f"```sh\n{line}\n```"))

    def test_retired_provider(self) -> None:
        self.assertTrue(
            audit.examples("The bundled PyTorch script hashes its interpreter.")
        )
        self.assertTrue(audit.examples("Both workers keep a node with a weak normal."))
        self.assertFalse(audit.examples("The former Python provider is retired."))

    def test_site(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            page = root / "index.html"
            page.write_text(
                '<a href="next/#ok">Next</a><a href="/sprezzatura/next/">Home</a>'
            )
            self.assertTrue(audit.site(root))
            (root / "next").mkdir()
            target = root / "next/index.html"
            target.write_text('<h2 id="other">Heading</h2>')
            self.assertTrue(audit.site(root))
            target.write_text('<h2 id="ok">Heading</h2>')
            self.assertFalse(audit.site(root))

    def test_current_guides(self) -> None:
        self.assertEqual(audit.sources(), [])
