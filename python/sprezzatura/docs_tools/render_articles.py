"""Convert staged Markdown to HTML fragments for the Fumadocs renderer."""

from __future__ import annotations

import argparse
import html
import json
import posixpath
import shutil
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote, unquote, urlsplit
from xml.etree.ElementTree import Element

import yaml
from generate_reference import check_navigation
from markdown import Markdown
from markdown.treeprocessors import Treeprocessor


def route(source: str) -> str:
    path = PurePosixPath(source)
    target = (
        path.parent if path.name in {"README.md", "index.md"} else path.with_suffix("")
    )
    return target.as_posix() + "/" if target.parts else ""


class Links(Treeprocessor):
    """Resolve Markdown links only. Raw HTML already uses output paths."""

    def __init__(self, md: Markdown, source: str) -> None:
        super().__init__(md)
        self.folder = posixpath.dirname(source)
        self.origin = route(source)

    def relative(self, href: str) -> str:
        parts = urlsplit(href)
        if parts.scheme or parts.netloc or not parts.path or parts.path.startswith("/"):
            return href
        target = posixpath.normpath(posixpath.join(self.folder, unquote(parts.path)))
        if target.endswith(".md"):
            target = route(target)
        path = posixpath.relpath(target or ".", self.origin or ".")
        if not target or target.endswith("/") or parts.path.endswith("/"):
            path += "/"
        return parts._replace(path=quote(path)).geturl()

    def run(self, root: Element) -> None:
        for node in root.iter():
            attr = {"a": "href", "img": "src"}.get(node.tag)
            if attr and attr in node.attrib:
                node.set(attr, self.relative(node.attrib[attr]))


class SearchText(HTMLParser):
    """Extract visible text without splitting highlighted source identifiers."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        if data != "¶":
            self.parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"p", "td", "th", "li", "br", "pre", "summary"}:
            self.parts.append(" ")


def headings(tokens: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for token in tokens:
        items.append(
            {
                "id": token["id"],
                "title": html.unescape(token["name"]),
                "depth": token["level"],
            }
        )
        items.extend(headings(token["children"]))
    return items


def article(docs: Path, source: str) -> dict[str, Any]:
    md = Markdown(
        extensions=[
            "admonition",
            "md_in_html",
            "attr_list",
            "footnotes",
            "tables",
            "toc",
            "pymdownx.superfences",
            "pymdownx.highlight",
            "pymdownx.details",
        ],
        extension_configs={"toc": {"permalink": True}},
    )
    md.treeprocessors.register(Links(md, source), "links", 1)
    body = md.convert((docs / source).read_text(encoding="utf-8"))
    toc = headings(md.toc_tokens)
    if not toc or toc[0]["depth"] != 1:
        raise ValueError(f"Missing page heading in {source}")
    text = SearchText()
    text.feed(body)
    text.close()
    return {
        "source": source,
        "url": route(source),
        "title": toc[0]["title"],
        "html": body,
        "toc": toc[1:],
        "text": " ".join("".join(text.parts).split()),
    }


def build(stage: Path, site: Path) -> None:
    docs = stage / "docs"
    if site.exists() and (not site.is_dir() or any(site.iterdir())):
        raise ValueError("Use an empty output directory")
    nav = yaml.safe_load((stage / "navigation.yml").read_text(encoding="utf-8"))["nav"]
    files = {p.relative_to(docs).as_posix() for p in docs.rglob("*") if p.is_file()}
    sources = check_navigation(nav, {name for name in files if name.endswith(".md")})
    if len({route(name) for name in sources}) != len(sources):
        raise ValueError("Duplicate article URL")

    # Reject unexpected assets instead of copying a local scan into a public site.
    for name in sorted(files - set(sources) - {"requirements.txt", "Doxyfile"}):
        path = PurePosixPath(name)
        if not (
            name in {"specification.lock.json", "assets/portal.js", "assets/portal.css"}
            or path.suffix == ".svg"
            or (path.parent == PurePosixPath("notebooks") and path.suffix == ".ipynb")
        ):
            raise ValueError(f"Unexpected documentation file {name}")
        destination = site / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(docs / name, destination)
    articles = [article(docs, name) for name in sources]
    (stage / "articles.json").write_text(
        json.dumps(articles, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("site", type=Path)
    args = parser.parse_args()
    build(args.stage, args.site)
