#!/usr/bin/env python3
"""Collect GCC gcov line coverage across engine/ and apps/native/ and enforce thresholds."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _audited_rel(raw_file: str, root: Path) -> str | None:
    p = Path(raw_file)
    if not p.is_absolute():
        p = root / p
    try:
        rel = p.resolve().relative_to(root).as_posix()
    except ValueError:
        return None
    if rel.startswith(("engine/tests/", "engine/fuzz/")):
        return None
    if rel.startswith(("engine/", "apps/native/")) and rel.endswith(
        (".h", ".hpp", ".c", ".cpp")
    ):
        return rel
    return None


def _parse_gcov_json(
    payload: str, root: Path, lines_by_file: dict[str, dict[int, int]]
) -> None:
    doc = json.loads(payload)
    for file_obj in doc.get("files", []):
        rel = _audited_rel(str(file_obj.get("file", "")), root)
        if not rel:
            continue
        counts = lines_by_file.setdefault(rel, {})
        for line in file_obj.get("lines", []):
            ln = int(line.get("line_number", 0))
            cnt = int(line.get("count", 0))
            if ln > 0:
                counts[ln] = max(counts.get(ln, 0), cnt)


def _find_gcov(explicit: str | None) -> str:
    candidates = [explicit] if explicit else ["gcov", "gcov-13", "gcov-12"]
    for cand in candidates:
        resolved = shutil.which(cand)
        if resolved:
            return resolved
    raise SystemExit("gcov executable not found in PATH")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build", required=True, type=Path, help="Coverage CMake build directory"
    )
    parser.add_argument(
        "--min-line-coverage",
        type=float,
        default=0.0,
        help="Minimum required percentage (0-100)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path for JSON summary",
    )
    parser.add_argument("--gcov", default=None, help="Explicit gcov binary")
    args = parser.parse_args(argv)

    root = _repo_root()
    build = args.build.resolve()
    gcda_files = sorted(
        p
        for p in build.rglob("*.gcda")
        if "engine/tests" not in p.as_posix() and "engine/fuzz" not in p.as_posix()
    )
    if not gcda_files:
        raise SystemExit(
            f"No .gcda execution data found under {build}; run CTest before coverage report"
        )

    gcov_bin = _find_gcov(args.gcov)
    lines_by_file: dict[str, dict[int, int]] = {}
    for gcda in gcda_files:
        proc = subprocess.run(
            [gcov_bin, "--json-format", "--stdout", str(gcda)],
            cwd=build,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            # Keep resilient across gcov invocations if an object has empty coverage units.
            continue
        _parse_gcov_json(proc.stdout, root, lines_by_file)

    total_lines = 0
    covered_lines = 0
    buckets: dict[str, list[int]] = {}
    for rel, counts in sorted(lines_by_file.items()):
        file_total = len(counts)
        file_cov = sum(1 for c in counts.values() if c > 0)
        total_lines += file_total
        covered_lines += file_cov
        parts = rel.split("/")
        group = (
            "/".join(parts[:3])
            if rel.startswith("engine/src/") and len(parts) >= 3
            else "/".join(parts[:2])
        )
        entry = buckets.setdefault(group, [0, 0])
        entry[0] += file_cov
        entry[1] += file_total

    if total_lines == 0:
        raise SystemExit("Zero executable source lines recorded in gcov coverage data")

    pct = round(100.0 * covered_lines / total_lines, 2)
    per_dir = {
        k: {
            "lines_covered": v[0],
            "lines_total": v[1],
            "line_coverage_pct": round(100.0 * v[0] / v[1], 2) if v[1] else 0.0,
        }
        for k, v in sorted(buckets.items())
    }
    report = {
        "tool": Path(gcov_bin).name,
        "gcda_files": len(gcda_files),
        "files_measured": len(lines_by_file),
        "lines_covered": covered_lines,
        "lines_total": total_lines,
        "line_coverage_pct": pct,
        "per_directory": per_dir,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    if pct < args.min_line_coverage:
        print(
            f"[FAIL] Line coverage {pct:.2f}% is below threshold {args.min_line_coverage:.2f}%",
            file=sys.stderr,
        )
        return 1
    print(
        f"[PASS] Line coverage {pct:.2f}% ({covered_lines}/{total_lines} lines >= {args.min_line_coverage:.2f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
