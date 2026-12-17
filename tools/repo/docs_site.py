"""MkDocs hooks for repository references and the verbatim status archive."""

import csv
import re
import subprocess
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from mkdocs.structure.files import File

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
REPO = "https://github.com/LimeGS/sprezzatura"
ARCHIVE = "migration/status-history.md"
LEGACY = "d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2"
REVISION = subprocess.check_output(
    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
).strip()
with (ROOT / "records/path-moves.csv").open(newline="") as stream:
    MOVES = {row["old_path"]: row["new_path"] for row in csv.DictReader(stream)}


def on_files(files, config):
    text = (ROOT / "records/status-history.md").read_text()
    files.append(File.generated(config, ARCHIVE, content=text))


def on_page_markdown(markdown, page, **kwargs):
    source = page.file.src_uri

    def destination(match: re.Match[str]) -> str:
        url = urlsplit(match[1])
        if url.scheme or url.netloc or not url.path:
            return match[0]
        target = (DOCS / source).parent / unquote(url.path)
        if target.resolve() == DOCS / "adr":
            return f"]({url.path.rstrip('/')}/README.md)"
        if source == ARCHIVE and url.path == "../docs/migration/STATUS.md":
            return "](STATUS.md)"
        if (
            source == "migration/STATUS.md"
            and target.resolve() == ROOT / "records/status-history.md"
        ):
            return "](status-history.md)"
        if target.resolve().is_relative_to(DOCS):
            return match[0]
        rel = target.resolve().relative_to(ROOT).as_posix()
        revision = REVISION
        if source == ARCHIVE and not target.exists():
            if rel.startswith("components/cli/"):
                revision = LEGACY
            else:
                rel = MOVES[rel]
        if revision == REVISION and not (ROOT / rel).exists():
            raise ValueError(f"{source}: missing repository path {rel}")
        kind = "tree" if (ROOT / rel).is_dir() else "blob"
        fragment = f"#{url.fragment}" if url.fragment else ""
        return f"]({REPO}/{kind}/{revision}/{quote(rel)}{fragment})"

    return re.sub(r"\]\(([^()\s]+)\)", destination, markdown)
