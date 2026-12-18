"""Check native shell examples, documentation indexes and rendered site links."""

import argparse
import json
import re
import shlex
import tomllib
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
CATALOGUE = json.loads((ROOT / "apps/native/catalogue.json").read_text())
COMMANDS = {tuple(row["command"]): row["options"] for row in CATALOGUE["commands"]}
EXECUTABLES = {
    name
    for folder in ("apps/native", "engine/src/nn")
    for name in re.findall(
        r"^\s*add_executable\((sprezzatura[\w-]*)\s",
        (ROOT / folder / "CMakeLists.txt").read_text(),
        re.MULTILINE,
    )
}
EXECUTABLES.update(
    tomllib.loads((ROOT / "python/sprezzatura/pyproject.toml").read_text())["project"][
        "scripts"
    ]
)
FENCE = re.compile(r"^```([^\n]*)\n(.*?)^```", re.MULTILINE | re.DOTALL)


def examples(text: str, cwd: Path = ROOT) -> list[str]:
    errors = re.findall(
        r"providers/pytorch/(?:smoke\.py|sprezzatura-ai)|\bsprezzatura-ai\b"
        r"|\bbundled\s+PyTorch\s+(?:script|provider)\b"
        r"|\bboth workers keep a node with a weak normal\b",
        text,
        re.IGNORECASE,
    )
    for language, block in FENCE.findall(text.partition("## Historical procedure")[0]):
        if language.strip() not in {"", "sh", "bash", "shell"}:
            continue
        for line in block.replace("\\\n", " ").splitlines():
            if not re.search(r"sprezzatura|\$exe|(?:tests|tools|benchmarks)/", line):
                continue
            try:
                tokens = shlex.split(line, comments=True)
            except ValueError as error:
                if "sprezzatura " in line:
                    errors.append(f"{line}: {error}")
                continue
            while tokens and re.match(r"^\w+=", tokens[0]):
                tokens.pop(0)
            if not tokens:
                continue
            exe = Path(tokens[0]).name
            if re.fullmatch(r"sprezzatura[\w-]*", exe) and exe not in EXECUTABLES:
                errors.append(f"unknown executable {exe}")
                continue
            if exe in {"python", "python3", "python3.12", "bash", "sh"}:
                for token in tokens[1:]:
                    if (
                        token.removeprefix("./").startswith(
                            (
                                "tools/",
                                "tests/",
                                "benchmarks/",
                                "python/sprezzatura/tests/",
                            )
                        )
                        and token.endswith((".py", ".sh"))
                        and not (cwd / token).is_file()
                    ):
                        errors.append(f"missing script {token}")
                continue
            if exe == "$exe" and re.search(
                r"^exe=.*sprezzatura-native", text, re.MULTILINE
            ):
                continue
            if exe not in {"sprezzatura", "$exe"} or len(tokens) < 2:
                continue
            if tokens[1] == "--help":
                continue
            key = tuple(tokens[1:3])
            if key not in COMMANDS:
                key = key[:1]
            if key in [tuple(row["command"]) for row in CATALOGUE["excluded"]]:
                continue
            if key not in COMMANDS:
                errors.append(f"unknown command: {line}")
                continue
            for token in tokens[len(key) + 1 :]:
                if token in {"|", "&&", ";", "--"}:
                    break
                if (
                    token.startswith("--")
                    and token[2:].split("=")[0] not in COMMANDS[key]
                ):
                    errors.append(f"{' '.join(key)}: unknown option {token}")
    return errors


def sources() -> list[str]:
    errors = []
    index = (DOCS / "README.md").read_text()
    decisions = (DOCS / "adr/README.md").read_text()
    for path in sorted((DOCS / "adr").glob("[0-9]*.md")):
        if f"]({path.name})" not in decisions:
            errors.append(f"missing from decision index: {path.name}")
    for path in (
        ROOT / "README.md",
        ROOT / "notebooks/README.md",
        ROOT / "CONTRIBUTING.md",
    ):
        errors.extend(f"{path.name}: {e}" for e in examples(path.read_text()))
    for section in ("guides", "tutorials", "ref", "explanation"):
        for path in sorted((DOCS / section).rglob("*.md")):
            name = path.relative_to(DOCS).as_posix()
            if f"]({name})" not in index:
                errors.append(f"missing from docs/README.md: {name}")
            cwd = ROOT / "studio" if name == "guides/studio/runbook.md" else ROOT
            errors.extend(f"{name}: {e}" for e in examples(path.read_text(), cwd))
    for row in CATALOGUE["commands"]:
        if row.get("guide") and not (ROOT / row["guide"]).is_file():
            errors.append(f"catalogue guide missing: {row['guide']}")
    return errors


class Links(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.urls: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for key, value in attrs:
            if value and key == "id":
                self.ids.add(value)
            if value and (tag, key) in {("a", "href"), ("img", "src")}:
                self.urls.add(value)


def site(root: Path) -> list[str]:
    root = root.resolve()
    pages = {}
    for path in root.rglob("*.html"):
        if path.relative_to(root).parts[0] == "reference":
            continue
        parser = Links()
        parser.feed(path.read_text())
        pages[path] = parser
    errors = [] if root / "index.html" in pages else ["missing site index"]
    for path, page in pages.items():
        for url in sorted(page.urls):
            link = urlsplit(url)
            if link.scheme or link.netloc:
                continue
            raw = unquote(link.path)
            # MkDocs renders absolute navigation URLs on the 404 page.
            if raw.startswith("/sprezzatura/"):
                raw = raw.removeprefix("/sprezzatura/") or "."
                target = (root / raw).resolve()
            else:
                target = (path.parent / raw).resolve() if raw else path
            if target.is_dir():
                target /= "index.html"
            if not target.is_relative_to(root) or not target.is_file():
                errors.append(f"{path.relative_to(root)}: missing {url}")
            elif (
                link.fragment
                and target in pages
                and unquote(link.fragment) not in pages[target].ids
            ):
                errors.append(f"{path.relative_to(root)}: unknown anchor {url}")
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path)
    args = parser.parse_args()
    problems = site(args.site) if args.site else sources()
    for problem in problems:
        print(problem)
    raise SystemExit(bool(problems))
