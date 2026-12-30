"""Issue 9 editorial review. Scan the complete corpus and reject new candidates."""

from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree

from generate_reference import CATALOGUE, ROOT, command_pages, python_pages
from parameter_reference import STAGES, command_index, recipe_tables, stage_links
from ste_dictionary import Entry, dictionary

BASE = ROOT / "records/ste-review.json"
OUT = ROOT / "build/ste-audit"
TOKEN = re.compile(r"[A-Za-z0-9]+(?:['’.-][a-zA-Z0-9]+)*")
CONTRACTION = re.compile(
    r"\b(?:\w+n['’]t|\w+['’](?:ll|ve|d|re|m)|(?:it|that|there|here|what|who|let|how|when|where)['’]s)\b",
    re.IGNORECASE,
)
BOUNDARY = re.compile(r"(?<=[.?!])(?:\s+|$)")
ACTION = r"(?:add|apply|check|choose|click|close|compare|copy|create|delete|do|enter|examine|install|keep|make|move|open|press|put|read|record|remove|repeat|replace|run|save|select|set|start|stop|take|turn|use|wait|write)"
PATTERNS = {
    "1.2": re.compile(
        r"^(?:check|inspect) (?:the|a|an|each|that|this|these|for|whether)\b",
        re.IGNORECASE,
    ),
    "1.3": re.compile(
        r"\bfollow (?:the |this |these )?(?:\w+ ){0,2}(?:instructions|procedures?|rules|steps|guide)\b",
        re.IGNORECASE,
    ),
    "1.14": re.compile(
        r"\b(?:colour|centre|behaviour|analyse|analysed|initialise|optimise|normalise|optimisation|normalisation|licence)\b",
        re.IGNORECASE,
    ),
    "3.2": re.compile(r"\b(?:would|might|ought to|used to be|had been)\b"),
    "3.7": re.compile(
        r"\b(?:do|perform|make|give|carry out) (?:a|an|the) (?:check|inspection|test|comparison|measurement|adjustment)\b",
        re.IGNORECASE,
    ),
    "4.5": re.compile(
        r"^(?:open|close|select|examine|remove|replace|check) (?:file|directory|image|mesh|volume|sheet|mask|command|window|panel|folder)\b",
        re.IGNORECASE,
    ),
    "4.2": CONTRACTION,
    "8.1": re.compile(";"),
    "3.4": re.compile(
        r"\b(?:(?:has|have|had)\s+(?:been|\w+ed|done|made|seen|written)|(?:will|would|could|should|must|can|may|might)\s+(?:have been|be\s+\w+ing))\b",
        re.IGNORECASE,
    ),
    "3.5": re.compile(
        r"\b(?:(?:is|are|was|were|while|before|after|by|when|without)\s+\w{2,}ing|using|including|following)\b",
        re.IGNORECASE,
    ),
    "3.6": re.compile(
        r"\b(?:be|is|are|was|were)\s+(?:not\s+)?(?:[a-z]+ed|done|made|given|written|shown|seen|taken)\b",
        re.IGNORECASE,
    ),
    "5.2": re.compile(
        rf"^{ACTION}\b.*?\b(?:and|then|or)\s+(?:then\s+)?{ACTION}\b", re.IGNORECASE
    ),
    "5.3": re.compile(r"^you\s+(?:must|should|can|need to)\b", re.IGNORECASE),
    "5.4": re.compile(rf"^{ACTION}\b.+\b(?:if|unless|when)\b", re.IGNORECASE),
    "5.5": re.compile(rf"^note\s*[:.-]\s*{ACTION}\b", re.IGNORECASE),
    "7.2": re.compile(
        r"^(?:warning|caution)\s*[:.-]\s*(?:the|a|an|you|this)\b", re.IGNORECASE
    ),
    "9.3": re.compile(
        r"\b(?:look up|set up|find out|go ahead|carry out|make up|shut down|turn off|turn on|check out|fill in|put into)\b",
        re.IGNORECASE,
    ),
}


# Keep clauses in parentheses for a separate count. One identifier represents
# their contribution to the containing sentence (8.5).
def counts(text: str) -> Iterator[int]:
    while part := re.search(r"\(([^()]*)\)", text):
        yield from counts(part[1])
        text = text[: part.start()] + " X " + text[part.end() :]
    for sentence in BOUNDARY.split(text):
        value = re.sub(r'“[^”]+”|"[^"]+"|‘[^’]+’', " X ", sentence)
        value = re.sub(
            r"\b(\d+(?:[.,]\d+)*)\s*(?:°C|mm|cm|km|m|µm|μm|um|s|ms|kg|g|GB|MB|GiB|MiB|Hz|kHz|bytes?|pixels?|voxels?)\b",
            " X ",
            value,
        )
        value = re.sub(r"(?<=\d),(?=\d{3}\b)", "", value)
        if value.strip():
            yield len(TOKEN.findall(value))


def clean(line: str) -> str:
    line = re.sub(
        r"\x60+[^\x60]+\x60+|<code>.*?</code>|\$\$.+?\$\$|\$[^$]+\$", " 0 ", line
    )
    line = re.sub(r"!?\[([^]]*)\]\((?:[^()]|\([^()]*\))*\)", r"\1", line)
    line = re.sub(r"<[a-zA-Z/!][^<>]*>|https?://\S+", " ", line)
    line = re.sub(r"\b\w*(?:_\w+)+\b", "0", line)
    return " ".join(html.unescape(line).replace("*", "").split())


def blocks(text: str) -> Iterator[tuple[int, str, str]]:
    """Keep source line numbers and paragraph boundaries, including wrapped list items."""
    fence = ""
    parts = []
    first = 0
    kind = "text"
    text = re.sub(
        r"<!--.*?-->", lambda m: "\n" * m[0].count("\n"), text, flags=re.DOTALL
    )
    for n, raw in enumerate([*text.splitlines(), ""], 1):
        line = raw.strip().lstrip(">").strip()
        if fence:
            if re.fullmatch(re.escape(fence) + re.escape(fence[0]) + "*", line):
                fence = ""
            continue
        if m := re.match(r"(\x60{3,}(?!.*\x60)|~{3,}|\$\$)", line):
            fence = (
                m[1]
                if not (line.startswith("$$") and line.endswith("$$") and len(line) > 2)
                else ""
            )
            line = ""
        marker = re.match(r"^(?:([-+*]|\d+[.)])\s+|(#+)\s+|(\|))", line)
        if parts and (marker or not line or kind == "heading"):
            yield first, kind, " ".join(parts)
            parts = []
        if not line:
            continue
        if marker and marker[3]:
            line = re.sub(r"`+[^`]+`+", "0", line)
            for cell in re.split(r"(?<!\\)\|", line):
                if value := clean(cell):
                    yield n, "table", value
            continue
        if not parts:
            first = n
            kind = (
                "heading"
                if marker and marker[2]
                else "step"
                if marker and marker[1][0].isdigit()
                else "text"
            )
        if value := clean(line[marker.end() :] if marker else line):
            parts.append(value)
    if fence:
        raise ValueError(f"Unclosed {fence} block")


def documents() -> Iterator[tuple[str, str]]:
    paths = (
        subprocess.check_output(
            [
                "git",
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                "-z",
                "--",
                "*.md",
                "*.mdx",
                "*.ipynb",
                "*.svg",
                "engine/include/*",
            ],
            cwd=ROOT,
        )
        .decode()
        .split("\0")
    )
    for name in sorted(set(paths) - {""}):
        path = ROOT / name
        if path.is_symlink():
            raise ValueError(f"Unexpected documentation link: {path}")
        if path.suffix in (".md", ".mdx"):
            yield name, path.read_text()
        elif path.suffix == ".ipynb":
            for i, cell in enumerate(json.loads(path.read_text())["cells"], 1):
                if cell["cell_type"] == "markdown":
                    yield f"{name}#cell-{i}", "".join(cell["source"])
        elif path.suffix == ".svg":
            tree = ElementTree.parse(path)
            yield (
                name,
                "\n\n".join(
                    " ".join(el.itertext())
                    for el in tree.iter()
                    if el.tag.split("}")[-1] in ("title", "desc", "text")
                ),
            )
        elif path.suffix in (".h", ".hpp") and len(path.relative_to(ROOT).parts) == 4:
            source = path.read_text()
            lines = [""] * len(source.splitlines())
            for i, line in enumerate(source.splitlines()):
                if m := re.search(r"//[/!]+<?\s*(.*)", line):
                    lines[i] = m[1]
            for m in re.finditer(r"/\*[*!].*?\*/", source, re.DOTALL):
                start = source.count("\n", 0, m.start())
                for i, line in enumerate(m[0][3:-2].splitlines()):
                    lines[start + i] = line.lstrip(" *")
            yield name, "\n".join(lines)

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "ref"
        root.mkdir()
        data = json.loads(CATALOGUE.read_text())
        for entry in data["commands"]:
            guide = Path(directory) / Path(entry["guide"]).relative_to("docs")
            if ".." in guide.parts or not (ROOT / entry["guide"]).is_file():
                raise ValueError("Invalid guide")
            guide.parent.mkdir(parents=True, exist_ok=True)
            guide.touch()
        cli = command_pages(root, data)
        yield "generated/ref/recipe.md", recipe_tables()
        yield "generated/ref/commands.md", command_index(cli)
        for stage, name in STAGES.items():
            yield f"generated/pipeline/{name}.md", stage_links(stage, cli)
        sdk = python_pages(root, "https://example.invalid/")
        for page in sorted([*cli.values(), *sdk.values()]):
            path = root / page
            source = path.read_text()
            if path.parent.name == "modules":
                source = re.sub(
                    r"^<code>(.+)</code>$", r"\1", source, flags=re.MULTILINE
                )
            yield "generated/ref/" + path.relative_to(root).as_posix(), source


class Lexicon:
    def __init__(self, rows: list[Entry]):
        self.index: dict[str, list[Entry]] = defaultdict(list)
        for row in rows:
            for form in row.forms:
                self.index[form].append(row)
                if row.pos == "n":
                    plural = form + "s"
                    if form.endswith(("sh", "ch", "s", "x", "z")):
                        plural = form + "es"
                    elif re.search("[^aeiou]y$", form):
                        plural = form[:-1] + "ies"
                    self.index[plural].append(row)
        self.max_words = max(len(word.split()) for word in self.index)
        self.prefixes = {r.word: r for r in rows if r.pos == "prefix"}
        self.pairs = [
            (
                re.compile(
                    r"\b"
                    + re.escape(left)
                    + r"\s+[^.!?;]+?\s+"
                    + re.escape(right)
                    + r"\b",
                    re.IGNORECASE,
                ),
                r,
            )
            for r in rows
            if " ... " in r.word
            for left, right in [r.word.split(" ... ")]
        ]
        self.modifiers = {
            form
            for form, entries in self.index.items()
            if all(r.pos in ("n", "adj") for r in entries)
        }
        self.modifiers.update(
            [
                "volume",
                "image",
                "mesh",
                "voxel",
                "surface",
                "field",
                "stage",
                "input",
                "output",
                "mask",
                "file",
                "directory",
                "grid",
                "solver",
                "pipeline",
                "sheet",
                "reconstruction",
                "command",
                "data",
                "model",
                "layer",
                "scan",
                "geometry",
            ]
        )

    def noun_group(self, sentence: str) -> bool:
        group = 0
        for word in re.findall(r"[A-Za-z-]+|[^\w\s]", sentence):
            group = group + 1 if word.lower() in self.modifiers else 0
            if group > 3:
                return True
        return False

    def lookup(self, text: str) -> Iterator[tuple[str, str, str]]:
        # A discontinuous construction does not consume the intervening words.
        for pattern, entry in self.pairs:
            for _ in pattern.finditer(text):
                yield (
                    entry.word,
                    "mixed",
                    f"+{entry.pos}@{entry.page} (check construction)",
                )
        spans = list(TOKEN.finditer(text))
        tokens = [t[0] for t in spans]
        i = 0
        while i < len(tokens):
            word = tokens[i]
            if any(c.isdigit() for c in word) or word in ("MUST", "SHOULD", "MAY"):
                i += 1
                continue
            for n in range(min(self.max_words, len(tokens) - i), 0, -1):
                key = (
                    " ".join(tokens[i : i + n])
                    .lower()
                    .removesuffix("'s")
                    .removesuffix("’s")
                )
                if n == 1 or (
                    key in self.index
                    and text[spans[i].start() : spans[i + n - 1].end()]
                    .lower()
                    .removesuffix("'s")
                    .removesuffix("’s")
                    == key
                ):
                    break
            i += n
            rows = self.index.get(key, [])
            if not rows:
                rows = [
                    entry
                    for prefix, entry in self.prefixes.items()
                    if key.startswith(prefix)
                ]
            ok = any(row.approved for row in rows)
            status = (
                "mixed"
                if ok and any(not row.approved for row in rows)
                else "listed"
                if ok
                else "other"
                if rows
                else "unlisted"
            )
            yield (
                key,
                status,
                ", ".join(
                    f"{'+' if r.approved else '-'}{r.pos}@{r.page}" for r in rows
                ),
            )


def grammar(kind: str, text: str) -> Iterator[tuple[str, str]]:
    if kind == "heading":
        for rule in ("1.14", "4.2", "8.1"):
            if PATTERNS[rule].search(text):
                yield rule, text
        return
    sentences = [s for s in BOUNDARY.split(text) if s]
    if re.match(r"^(?:warning|caution)\b", text, re.IGNORECASE) and len(sentences) < 2:
        yield "7.3", text
    if len(sentences) > 6:
        yield "6.6", text
    for sentence in sentences:
        imperative = kind == "step" or bool(
            re.match(rf"^{ACTION}\b", sentence, re.IGNORECASE)
        )
        size = max(counts(sentence), default=0)
        if size > (20 if imperative else 25):
            yield "5.1" if imperative else "6.3", sentence
        for rule, pattern in PATTERNS.items():
            if pattern.search(sentence):
                yield rule, sentence


def scan(
    lex: Lexicon, docs: Iterator[tuple[str, str]], out: Path
) -> dict[str, dict[str, int]]:
    out.mkdir(parents=True, exist_ok=True)
    budget = {}
    stats = Counter()
    vocabulary = Counter()
    with (
        (out / "review.jsonl").open("w") as report,
        (out / "coverage.tsv").open("w") as coverage,
    ):
        print(
            "source\tblocks\twords\tlisted\tmixed\tother\tunlisted\tgrammar",
            file=coverage,
        )
        for path, source in docs:
            seen = Counter()
            tally = Counter()
            for line, kind, block in blocks(source):
                tally["blocks"] += 1
                for word, status, reference in lex.lookup(block):
                    tally["words"] += 1
                    tally[status] += 1
                    vocabulary[word, status, reference] += 1
                    if status in ("other", "unlisted", "mixed"):
                        key = status[0] + " " + word
                        seen[key] += 1
                        print(
                            json.dumps(
                                [path, line, key, reference, block[:200]],
                                ensure_ascii=False,
                            ),
                            file=report,
                        )
                candidates = list(grammar(kind, block))
                if lex.noun_group(block):
                    candidates.append(("2.1", block))
                for rule, sentence in candidates:
                    tally["grammar"] += 1
                    stats[rule] += 1
                    key = rule + " " + sha256(sentence.encode()).hexdigest()[:16]
                    seen[key] += 1
                    print(
                        json.dumps([path, line, key, "", sentence], ensure_ascii=False),
                        file=report,
                    )
            print(
                path,
                *(
                    tally[k]
                    for k in (
                        "blocks",
                        "words",
                        "listed",
                        "mixed",
                        "other",
                        "unlisted",
                        "grammar",
                    )
                ),
                file=coverage,
                sep="\t",
            )
            stats.update(tally)
            stats["documents"] += 1
            if seen:
                budget[path] = dict(sorted(seen.items()))
    with (out / "vocabulary.tsv").open("w") as f:
        print("word\tstatus\tpos@page\tuses", file=f)
        for row, count in sorted(vocabulary.items()):
            print(*row, count, sep="\t", file=f)
    (out / "summary.json").write_text(
        json.dumps(stats, indent=2, sort_keys=True) + "\n"
    )
    print(dict(stats))
    return budget


def increases(current: dict, baseline: dict) -> dict:
    return {
        path: diff
        for path, issues in current.items()
        if (diff := Counter(issues) - Counter(baseline.get(path, {})))
    }


def check(rows: list[Entry], out: Path = OUT, baseline: Path = BASE) -> int:
    current = scan(Lexicon(rows), documents(), out)
    candidate = out / "candidate.json"
    candidate.write_text(
        "{\n"
        + ",\n".join(
            "  "
            + json.dumps(k)
            + ": "
            + json.dumps(v, ensure_ascii=False, separators=(",", ":"))
            for k, v in current.items()
        )
        + "\n}\n"
    )
    record = json.loads(baseline.read_text())
    new = increases(current, record)
    stale = increases(record, current)
    (out / "changes.json").write_text(
        json.dumps({"added": new, "removed": stale}, indent=2, sort_keys=True) + "\n"
    )
    if stale:
        print(
            f"Remove obsolete entries from {baseline} for {len(stale)} documents. Compare with {candidate}.",
            file=sys.stderr,
        )
    if new:
        print(
            f"Review additional candidates in {len(new)} documents. See {out}/review.jsonl",
            file=sys.stderr,
        )
        with (out / "review.jsonl").open() as stream:
            left = 15
            for item in stream:
                path, line, key, reference, block = json.loads(item)
                if key in new.get(path, {}):
                    print(
                        f"{path}:{line} {key} {reference} {block[:110]}",
                        file=sys.stderr,
                    )
                    left -= 1
                    if not left:
                        break
        return 1
    return int(bool(stale))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    sys.exit(check(dictionary(parser.parse_args().pdf)))
