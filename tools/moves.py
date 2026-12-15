"""Automate git mv renames and repo-relative reference rewrites across phases.

Dry-run by default. Pass --apply to execute git mv or write rewritten files.
"""

from __future__ import annotations

import argparse
import csv
import posixpath
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote


def find_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "AGENTS.md").is_file() and (parent / "CMakeLists.txt").is_file():
            return parent
    raise RuntimeError("Could not locate repository root")


ROOT = find_root()

EXCLUDED_PREFIXES = (
    "components/core/",
    "components/cli/",
    "studio/",
    "provenance/",
    "docs/migration/evidence/",
    "records/evidence/",
    "docs/spec-reports/",
    "records/spec-reports/",
)
EXCLUDED_FILES = {
    "docs/migration/state.json",
    "records/state.json",
    "docs/migration/files.csv",
    "records/inventory/files.csv",
    "docs/migration/dependencies.csv",
    "records/inventory/dependencies.csv",
    "docs/migration/parallel-affine.patch",
    "records/inventory/parallel-affine.patch",
    "docs/specification.lock.json",
    "records/status-history.md",
    "records/path-moves.csv",
}
TEXT_SUFFIXES = {
    ".md",
    ".py",
    ".sh",
    ".yml",
    ".yaml",
    ".cmake",
    ".toml",
    ".json",
    ".hpp",
    ".h",
    ".cpp",
    ".cu",
    ".cuh",
    ".csv",
    ".txt",
}
TEXT_NAMES = {"CMakeLists.txt", "Makefile", "Dockerfile"}


def load_mappings(
    map_path: Path, dir_args: list[str]
) -> tuple[dict[str, str], dict[str, str]]:
    file_map: dict[str, str] = {}
    with map_path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            old_p = row["old_path"].strip().strip("/")
            new_p = row["new_path"].strip().strip("/")
            if old_p and new_p and old_p != new_p:
                file_map[old_p] = new_p
    dir_map: dict[str, str] = {}
    for item in dir_args:
        old_d, sep, new_d = item.partition("=")
        if not sep:
            raise ValueError(f"Expected old=new for --dir, got {item!r}")
        dir_map[old_d.strip().strip("/")] = new_d.strip().strip("/")
    return file_map, dir_map


def tracked_files() -> list[str]:
    raw = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z"])
    return [p.decode("utf-8") for p in raw.split(b"\0") if p]


def is_excluded(path: str) -> bool:
    return path in EXCLUDED_FILES or path.startswith(EXCLUDED_PREFIXES)


def is_text_target(path: str) -> bool:
    if is_excluded(path):
        return False
    p = Path(path)
    return p.suffix in TEXT_SUFFIXES or p.name in TEXT_NAMES or path.endswith(".Dockerfile")


def map_target(
    target: str, file_map: dict[str, str], dir_map: dict[str, str]
) -> str:
    if target in file_map:
        return file_map[target]
    for old_d in sorted(dir_map, key=len, reverse=True):
        if target == old_d:
            return dir_map[old_d]
        if target.startswith(old_d + "/"):
            return dir_map[old_d] + target[len(old_d) :]
    return target


def _code_spans(line: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    pos = 0
    while True:
        start = line.find("`", pos)
        if start == -1:
            break
        end = line.find("`", start + 1)
        if end == -1:
            break
        spans.append((start, end + 1))
        pos = end + 1
    return spans


def _in_spans(idx: int, spans: list[tuple[int, int]]) -> bool:
    return any(s <= idx < e for s, e in spans)


def _rewrite_literal_line(
    text: str, pattern: re.Pattern[str], replacements: dict[str, str]
) -> str:
    return pattern.sub(lambda m: replacements[m.group(1)], text)


def _build_literal_pattern(
    file_map: dict[str, str], dir_map: dict[str, str]
) -> tuple[re.Pattern[str] | None, dict[str, str]]:
    replacements = {**file_map, **dir_map}
    if not replacements:
        return None, {}
    keys = sorted(replacements, key=len, reverse=True)
    # Match exact repo-root paths bounded on the left by safe delimiters or explicit root markers.
    left = (
        r"(?:(?<=^)|(?<=[^A-Za-z0-9_./-])|"
        r"(?<=(?:\.\./){3})|(?<=(?:\.\./){2})|(?<=\.\./)|"
        r"(?<=/src/)|(?<=\$root/)|(?<=\$ROOT/)|(?<=\$\{ROOT\}/)|"
        r"(?<=\$\{PROJECT_SOURCE_DIR\}/)|(?<=\$\{CMAKE_SOURCE_DIR\}/)|"
        r"(?<=HEAD:)|(?<=\{head\}:))"
    )
    dir_keys = set(dir_map)
    branches = []
    for k in keys:
        esc = re.escape(k)
        if k in dir_keys:
            branches.append(rf"{esc}(?=$|/|[^A-Za-z0-9_.-])")
        else:
            branches.append(rf"{esc}(?=$|[^A-Za-z0-9_./-])")
    pat = re.compile(left + "(" + "|".join(branches) + ")", re.MULTILINE)
    return pat, replacements


def rewrite_markdown(
    doc_path: str,
    text: str,
    file_map: dict[str, str],
    dir_map: dict[str, str],
    rev_map: dict[str, str],
    literal_pat: re.Pattern[str] | None,
    replacements: dict[str, str],
) -> str:
    old_doc = rev_map.get(doc_path, doc_path)
    old_dir = "" if old_doc == "apps/native/README.md" else posixpath.dirname(old_doc)
    new_dir = "" if doc_path == "apps/native/README.md" else posixpath.dirname(doc_path)

    link_re = re.compile(r"\]\(\s*(<?)([^)> \t]*)(>?)")
    out_lines: list[str] = []
    fence: str | None = None

    for raw_line in text.splitlines(keepends=True):
        ending = ""
        line = raw_line
        if raw_line.endswith("\r\n"):
            line, ending = raw_line[:-2], "\r\n"
        elif raw_line.endswith("\n"):
            line, ending = raw_line[:-1], "\n"

        marker = re.match(r"\s*(`{3,}|~{3,})", line)
        if marker:
            if not fence:
                fence = marker.group(1)
            elif marker.group(1).startswith(fence):
                fence = None
            out_lines.append(raw_line)
            continue

        if fence:
            if literal_pat:
                line = _rewrite_literal_line(line, literal_pat, replacements)
            out_lines.append(line + ending)
            continue

        spans = _code_spans(line)
        # First rewrite Markdown link destinations outside inline code spans.
        pieces: list[str] = []
        cursor = 0
        for m in link_re.finditer(line):
            if _in_spans(m.start(), spans):
                continue
            href = unquote(m.group(2))
            if not href or re.match(r"(?:https?://|mailto:)", href):
                continue
            file_part, sep, anchor = href.partition("#")
            if not file_part:
                continue
            old_target = posixpath.normpath(posixpath.join(old_dir, file_part))
            new_target = map_target(old_target, file_map, dir_map)
            if old_dir == new_dir and new_target == old_target:
                continue
            rel = posixpath.relpath(new_target, new_dir or ".")
            new_href = f"{rel}{sep}{anchor}"
            pieces.append(line[cursor : m.start(2)])
            pieces.append(new_href)
            cursor = m.end(2)
        pieces.append(line[cursor:])
        rebuilt = "".join(pieces)

        # Then rewrite repo-root literals inside inline code spans only.
        if literal_pat and "`" in rebuilt:
            spans2 = _code_spans(rebuilt)
            if spans2:
                code_pieces: list[str] = []
                cpos = 0
                for s, e in spans2:
                    code_pieces.append(rebuilt[cpos:s])
                    code_pieces.append(
                        _rewrite_literal_line(rebuilt[s:e], literal_pat, replacements)
                    )
                    cpos = e
                code_pieces.append(rebuilt[cpos:])
                rebuilt = "".join(code_pieces)

        out_lines.append(rebuilt + ending)

    return "".join(out_lines)


def do_git_mv(file_map: dict[str, str], apply: bool) -> int:
    moved = 0
    for old_p, new_p in file_map.items():
        src = ROOT / old_p
        dst = ROOT / new_p
        if not src.exists():
            raise FileNotFoundError(f"Source does not exist: {old_p}")
        if dst.exists():
            raise FileExistsError(f"Destination already exists: {new_p}")
        if apply:
            dst.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "-C", str(ROOT), "mv", old_p, new_p], check=True)
        else:
            print(f"git mv {old_p} {new_p}")
        moved += 1
    print(f"{'Moved' if apply else 'Would move'} {moved} file(s).")
    return 0


def do_rewrite(
    file_map: dict[str, str], dir_map: dict[str, str], apply: bool
) -> int:
    rev_map = {v: k for k, v in file_map.items()}
    literal_pat, replacements = _build_literal_pattern(file_map, dir_map)
    changed = 0
    for rel in tracked_files():
        if not is_text_target(rel):
            continue
        path = ROOT / rel
        if not path.is_file() or path.is_symlink():
            continue
        original = path.read_text(encoding="utf-8")
        if path.suffix == ".md":
            updated = rewrite_markdown(
                rel, original, file_map, dir_map, rev_map, literal_pat, replacements
            )
        elif literal_pat:
            updated = _rewrite_literal_line(original, literal_pat, replacements)
        else:
            updated = original
        if updated != original:
            changed += 1
            if apply:
                path.write_text(updated, encoding="utf-8", newline="")
            else:
                print(f"rewrite {rel}")
    print(f"{'Rewrote' if apply else 'Would rewrite'} {changed} file(s).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, type=Path, help="CSV with old_path,new_path")
    parser.add_argument(
        "--dir",
        action="append",
        default=[],
        help="Optional directory prefix rewrite old_dir=new_dir",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--git-mv", action="store_true")
    group.add_argument("--rewrite", action="store_true")
    parser.add_argument("--apply", action="store_true", help="Modify files (default dry-run)")
    args = parser.parse_args()
    file_map, dir_map = load_mappings(args.map, args.dir)
    if args.git_mv:
        return do_git_mv(file_map, args.apply)
    return do_rewrite(file_map, dir_map, args.apply)


if __name__ == "__main__":
    raise SystemExit(main())
