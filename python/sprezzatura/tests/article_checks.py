"""Regression examples for the static portal and its private preview slots."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs_tools"))
from render_articles import build


class ArticleChecks(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.stage = Path(temp.name)
        self.site = self.stage / "site"
        self.docs = self.stage / "docs"
        (self.docs / "pipeline").mkdir(parents=True)
        (self.stage / "navigation.yml").write_text(
            "nav: [README.md, pipeline/README.md, pipeline/field.md]"
        )
        (self.docs / "README.md").write_text("# Home\n\n[Guide](pipeline/README.md)")
        (self.docs / "pipeline/README.md").write_text("# Pipeline")
        (self.docs / "pipeline/field.md").write_text(
            """# Winding `field`

<div class="page-state" data-state="Current">Current</div>

[Guide](README.md) · [Home](../README.md?q=1#home)
[External](https://example.org/sample.md)
![Map](map.svg)
<a href="../run.ipynb" download>Download</a>

## Example {#field}

<div data-ct-stage="field"></div>

??? example "Show code"

    ```python
    print("test")
    ```

## Check
## Check
"""
        )

    def test_routes_content_and_assets(self) -> None:
        (self.docs / "pipeline/map.svg").write_text("<svg/>")
        (self.docs / "Doxyfile").touch()
        build(self.stage, self.site)
        pages = json.loads((self.stage / "articles.json").read_text())
        self.assertEqual(
            [p["url"] for p in pages], ["", "pipeline/", "pipeline/field/"]
        )
        page = pages[2]
        self.assertEqual(page["title"], "Winding field")
        self.assertEqual([h["id"] for h in page["toc"]], ["field", "check", "check_1"])
        self.assertIn("Download", page["text"])
        for fragment in (
            'href="../"',
            'href="../../?q=1#home"',
            'href="https://example.org/sample.md"',
            'src="../map.svg"',
            '<a href="../run.ipynb" download>',
            '<div data-ct-stage="field"></div>',
            'data-state="Current"',
            "<details",
            "<pre",
        ):
            self.assertIn(fragment, page["html"])
        self.assertFalse((self.site / "Doxyfile").exists())
        self.assertEqual((self.site / "pipeline/map.svg").read_text(), "<svg/>")

    def test_unexpected_private_file_stops_the_build(self) -> None:
        (self.docs / "ct.npy").touch()
        with self.assertRaisesRegex(ValueError, "ct.npy"):
            build(self.stage, self.site)
        self.assertFalse((self.site / "ct.npy").exists())


if __name__ == "__main__":
    unittest.main()
