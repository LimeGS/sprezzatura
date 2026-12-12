"""The generated wiki pages (docs/wiki, mirrored to the GitHub wiki) match the code."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_generated_wiki_pages_are_current():
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "wiki.py"), "--check"], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_wiki_links_point_to_existing_pages():
    import re

    pages = {path.stem for path in (ROOT / "docs" / "wiki").glob("*.md")}
    missing = set()
    for path in (ROOT / "docs" / "wiki").glob("*.md"):
        for link in re.findall(r"\[\[([^\]]+)\]\]", path.read_text()):
            target = link.split("|")[-1].strip().replace(" ", "-")
            if target not in pages:
                missing.add(f"{path.name}: {link}")
        for target in re.findall(r"\]\(([A-Z][A-Za-z-]+)(?:#[^)]*)?\)", path.read_text()):
            if target not in pages:
                missing.add(f"{path.name}: {target}")
    assert not missing, sorted(missing)
