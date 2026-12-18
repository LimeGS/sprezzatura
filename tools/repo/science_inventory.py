"""Index historical and SDK Python callables without importing either product."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import re
import runpy
import sys
from collections import Counter
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "core": "components/core/src",
    "sdk": "python/sprezzatura/src/sprezzatura",
}
MAP = "records/inventory/science-map.csv"
HELPERS = "records/inventory/science-helpers.csv"
HELPER_COLUMNS = ["module", "role", "comparison", "definitions"]
ROLES = {
    "binding",
    "checkpoint",
    "constraints",
    "control",
    "dispatch",
    "encoding",
    "geometry",
    "identity",
    "inference",
    "numerics",
    "resources",
    "sampling",
    "storage",
    "validation",
    "verification",
}
ABI = re.compile(r"wf_[a-z0-9_]+_v[0-9]+")
COLUMNS = ["module", "definitions", "kind", "header", "symbol", "test", "scope"]


@dataclass(frozen=True)
class Link:
    kind: str
    header: str = ""
    symbol: str = ""
    test: str = ""
    scope: str = ""


@dataclass(frozen=True)
class Helper:
    role: str
    comparison: str
    route: Link


@dataclass(frozen=True)
class Entry:
    source: str
    line: int
    column: int
    definition: str
    form: str
    visibility: str
    abi_references: str
    review: Link
    site: str
    helper: Helper | None = None


class Definitions(ast.NodeVisitor):
    """Track lexical ownership. A nested call belongs to its own definition."""

    def __init__(self):
        self.path = []
        self.items = []
        self.current = None
        self.depth = 0

    def visit_ClassDef(self, node):
        self.path.append(node.name)
        self.generic_visit(node)
        self.path.pop()

    def visit_FunctionDef(self, node):
        name = node.name if not isinstance(node, ast.Lambda) else "<lambda>"
        if isinstance(node, ast.Lambda):
            form = "lambda"
        elif any(
            (isinstance(d, ast.Name) and d.id == "overload")
            or (isinstance(d, ast.Attribute) and d.attr == "overload")
            for d in node.decorator_list
        ):
            form = "overload"
        else:
            form = "async" if isinstance(node, ast.AsyncFunctionDef) else "def"
        outer = self.current
        self.current = set()
        self.path.append(name)
        visibility = "nested" if self.depth else "public-name"
        if form == "lambda" or any(part.startswith("_") for part in self.path):
            visibility = "internal"
        self.items.append((node, ".".join(self.path), form, visibility, self.current))
        self.depth += 1
        self.generic_visit(node)
        self.depth -= 1
        self.path.pop()
        self.current = outer

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_Lambda = visit_FunctionDef

    def visit_Attribute(self, node):
        if self.current is not None and ABI.fullmatch(node.attr):
            self.current.add(node.attr)
        self.generic_visit(node)

    def visit_Constant(self, node):
        if (
            self.current is not None
            and isinstance(node.value, str)
            and ABI.fullmatch(node.value)
        ):
            self.current.add(node.value)


def read_links(root):
    links = {}
    headers = {}
    with (root / MAP).open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, []) != COLUMNS:
            raise ValueError("unexpected science map columns")
        for module, definitions, kind, header, symbol, test, scope in reader:
            if not scope.strip() or not definitions.split():
                raise ValueError(f"missing scope or definitions for {module}")
            if kind in {"candidate", "alternative"}:
                if not re.fullmatch(r"\w+\.h(?:pp)?", header):
                    raise ValueError(f"invalid header for {module}")
                if header not in headers:
                    raw = (root / "engine/include/wf" / header).read_text(
                        encoding="utf-8"
                    )
                    headers[header] = re.sub(
                        r"//[^\n]*|/\*.*?\*/", "", raw, flags=re.DOTALL
                    )
                if not symbol.isidentifier() or not re.search(
                    rf"\b{re.escape(symbol)}\s*\(", headers[header]
                ):
                    raise ValueError(f"missing declaration {header} {symbol}")
                if (
                    not re.fullmatch(
                        r"(?:[a-z0-9_-]+/)*[a-z0-9_-]+\.(?:cpp|py|sh)", test
                    )
                    or not (root / test).is_file()
                ):
                    raise ValueError(f"missing test for {module} {symbol}")
            elif kind not in {"gap", "ai", "reference", "control"} or any(
                [header, symbol, test]
            ):
                raise ValueError(f"invalid classification for {module} {definitions}")
            for name in definitions.split():
                if name == "*" and kind not in {"ai", "reference", "control"}:
                    raise ValueError(f"blanket scientific match in {module}")
                if (module, name) in links:
                    raise ValueError(f"duplicate mapping for {module}.{name}")
                links[module, name] = Link(kind, header, symbol, test, scope)
    return links


def classify_helpers(root: Path, entries: list[Entry]) -> list[Entry]:
    """Resolve comparison targets separately from direct counterpart claims."""
    public = {
        row.site.partition("#")[0]: row.review
        for row in entries
        if row.visibility == "public-name"
        and row.review.kind not in {"signature", "review"}
    }
    pending = {
        row.site
        for row in entries
        if row.visibility != "public-name" and row.review.kind == "review"
    }
    helpers: dict[str, Helper] = {}
    with (root / HELPERS).open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, []) != HELPER_COLUMNS:
            raise ValueError("unexpected helper map columns")
        for module, role, comparison, names in reader:
            if role not in ROLES or not names.split():
                raise ValueError(f"invalid role or definitions for {module}")
            if comparison not in public:
                raise ValueError(f"missing public comparison {comparison}")
            for name in names.split():
                site = f"{module}:{name}"
                if site in helpers:
                    raise ValueError(f"duplicate helper {site}")
                if site not in pending:
                    raise ValueError(f"stale or ineligible helper {site}")
                # A nested function has a known enclosing comparison. Private
                # module helpers can instead support callers in other modules.
                owner = name
                while "." in owner:
                    owner = owner.rsplit(".", 1)[0]
                    enclosing = f"{module}:{owner}"
                    if enclosing in public:
                        if comparison != enclosing:
                            raise ValueError(f"expected {enclosing} for {site}")
                        break
                helpers[site] = Helper(role, comparison, public[comparison])

    return [
        replace(row, review=Link("helper"), helper=helpers[row.site])
        if row.site in helpers
        else row
        for row in entries
    ]


def inventory(root):
    links = read_links(root)
    unused = set(links)
    entries = []
    paths = {}
    for owner, prefix in SOURCES.items():
        base = root / prefix
        if owner == "core" and root == ROOT:
            modules = runpy.run_path(str(ROOT / "tools/repo/sources.py"))[
                "core_modules"
            ]()
            sources = ((base / name, data) for name, data in modules.items())
        elif base.is_dir():
            sources = ((p, p.read_bytes()) for p in sorted(base.rglob("*.py")))
        else:
            raise ValueError(f"missing source directory {prefix}")
        for path, source in sources:
            name = path.relative_to(root).as_posix()
            paths[name] = hashlib.sha256(source).hexdigest()
            mod = owner + "." + ".".join(path.relative_to(base).with_suffix("").parts)
            default = (
                Link("vendor") if mod.startswith("cli._vendor.") else Link("review")
            )
            if (mod, "*") in links:
                unused.discard((mod, "*"))
                default = links[mod, "*"]
            scan = Definitions()
            scan.visit(ast.parse(source, filename=name))
            counts = Counter(item[1] for item in scan.items)
            seen: Counter[str] = Counter()
            for node, label, form, visibility, refs in scan.items:
                site = f"{mod}:{label}"
                if counts[label] > 1:
                    seen[label] += 1
                    site += f"#{seen[label]}"
                if form == "overload":
                    link = Link("signature")
                else:
                    unused.discard((mod, label))
                    link = links.get((mod, label), default)
                entries.append(
                    Entry(
                        name,
                        node.lineno,
                        node.col_offset,
                        label,
                        form,
                        visibility,
                        " ".join(sorted(refs)),
                        link,
                        site,
                    )
                )
    if unused:
        raise ValueError(f"stale science mappings {sorted(unused)}")
    return paths, classify_helpers(root, entries)


def summary(paths, entries):
    def digest(data):
        return hashlib.sha256(
            json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def unclassified(prefix):
        pending = [
            row
            for row in entries
            if row.review.kind == "review" and row.source.startswith(prefix + "/")
        ]
        return {
            "definitions": len(pending),
            "public_names": sum(row.visibility == "public-name" for row in pending),
        }

    return {
        "scope": "source inventory only",
        "modules": len(paths),
        "source_sha256": digest(paths),
        "entries_sha256": digest([asdict(row) for row in entries]),
        "definitions": len(entries),
        "kinds": dict(Counter(row.review.kind for row in entries)),
        "public_names": dict(
            Counter(
                row.review.kind for row in entries if row.visibility == "public-name"
            )
        ),
        "helpers": {
            "roles": dict(Counter(row.helper.role for row in entries if row.helper)),
            "comparisons": dict(
                Counter(row.helper.route.kind for row in entries if row.helper)
            ),
        },
        "unclassified": {
            owner: unclassified(prefix) for owner, prefix in SOURCES.items()
        },
        "files": {
            owner: sum(path.startswith(prefix + "/") for path in paths)
            for owner, prefix in SOURCES.items()
        },
    }


def report(entries, output):
    writer = csv.writer(output, lineterminator="\n")
    direct = [
        f.name for f in fields(Entry) if f.name not in {"review", "site", "helper"}
    ]
    writer.writerow(
        direct
        + COLUMNS[2:]
        + ["site", "role", "comparison"]
        + [f"comparison_{column}" for column in COLUMNS[2:]]
    )
    for row in entries:
        helper = row.helper or Helper("", "", Link(""))
        writer.writerow(
            [getattr(row, key) for key in direct]
            + list(asdict(row.review).values())
            + [row.site, helper.role, helper.comparison]
            + list(asdict(helper.route).values())
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv", action="store_true", help="print rows instead of counts"
    )
    parser.add_argument(
        "--kind", choices=["gap", "review", "candidate", "alternative", "helper"]
    )
    parser.add_argument(
        "--public", action="store_true", help="only non-private names outside functions"
    )
    parser.add_argument(
        "--role", choices=sorted(ROLES), help="only helpers in this role"
    )
    args = parser.parse_args()
    try:
        paths, rows = inventory(ROOT)
    except (ValueError, OSError, SyntaxError, csv.Error) as exc:
        parser.error(str(exc))
    if args.kind:
        rows = [row for row in rows if row.review.kind == args.kind]
    if args.role:
        rows = [row for row in rows if row.helper and row.helper.role == args.role]
    if args.public:
        rows = [row for row in rows if row.visibility == "public-name"]
    if args.csv:
        report(rows, sys.stdout)
    else:
        print(json.dumps(summary(paths, rows), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
