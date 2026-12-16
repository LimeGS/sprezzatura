#!/usr/bin/env python3
"""Run clang-tidy across C++ translation units using compile_commands.json."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_SKIP_PREFIXES = (
    "-fconcepts-diagnostics-depth",
    "-fdiagnostics-color",
    "-fno-fat-lto-objects",
    "-fstack-clash-protection",
    "-fcf-protection",
    "-fprofile-abs-path",
    "-fprofile-arcs",
    "-ftest-coverage",
    "--coverage",
    "-fsanitize=",
    "-Werror=",
)

_SKIP_EXACT = {
    "-coverage",
    "-pipe",
    "-Werror",
}

_HARDENED_REL_FILES = {
    "engine/src/sampling/ct.cpp",
    "engine/src/workflow/json.cpp",
    "engine/src/workflow/arrays.cpp",
    "engine/src/workflow/observations.cpp",
    "engine/src/workflow/retained.cpp",
    "engine/src/workflow/patch_keys.cpp",
}

_HARDENED_REL_PREFIXES = (
    "apps/native/",
    "engine/src/solvers/",
    "engine/src/storage/",
    "engine/src/nn/",
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _find_clang_tidy(explicit: str | None) -> str:
    candidates = (
        [explicit]
        if explicit
        else ["clang-tidy", "clang-tidy-18", "clang-tidy-19", "clang-tidy-17"]
    )
    for cand in candidates:
        resolved = shutil.which(cand)
        if resolved:
            return resolved
    raise SystemExit("clang-tidy executable not found in PATH")


def _clean_arguments(entry: dict[str, object]) -> list[str]:
    if "arguments" in entry and isinstance(entry["arguments"], list):
        raw = [str(arg) for arg in entry["arguments"]]
    elif "command" in entry and isinstance(entry["command"], str):
        raw = shlex.split(entry["command"])
    else:
        return []
    cleaned: list[str] = []
    skip_next = False
    for index, arg in enumerate(raw):
        if skip_next:
            skip_next = False
            continue
        if index == 0 and Path(arg).name in {"ccache", "sccache"}:
            continue
        if arg in _SKIP_EXACT or any(
            arg.startswith(prefix) for prefix in _SKIP_PREFIXES
        ):
            continue
        cleaned.append(arg)
    return cleaned


def _in_hardened_scope(rel: str) -> bool:
    return rel in _HARDENED_REL_FILES or any(
        rel.startswith(p) for p in _HARDENED_REL_PREFIXES
    )


def _audited_entries(
    db: list[dict[str, object]],
    root: Path,
    only_paths: list[str],
    scope: str,
) -> tuple[list[dict[str, object]], list[tuple[Path, str]]]:
    allowed_roots = (
        (root / "engine" / "src").resolve(),
        (root / "apps" / "native").resolve(),
    )
    filters = [Path(p).resolve() for p in only_paths] if only_paths else None
    seen: set[tuple[Path, bool]] = set()
    cleaned_db: list[dict[str, object]] = []
    targets: list[tuple[Path, str]] = []

    for entry in db:
        file_val = entry.get("file")
        directory_val = entry.get("directory")
        if not isinstance(file_val, str) or not isinstance(directory_val, str):
            continue
        src = Path(file_val)
        if not src.is_absolute():
            src = Path(directory_val) / src
        src = src.resolve()
        if src.suffix == ".cu":
            continue
        if not any(src == base or base in src.parents for base in allowed_roots):
            continue
        rel = src.relative_to(root).as_posix()
        if scope == "hardened" and not _in_hardened_scope(rel):
            continue
        if filters is not None and not any(
            src == f or f in src.parents for f in filters
        ):
            continue

        args = _clean_arguments(entry)
        if not args:
            continue
        sdk_mode = any("-DSPREZZATURA_SDK" in a for a in args)
        key = (src, sdk_mode)
        if key in seen:
            continue
        seen.add(key)

        new_entry = dict(entry)
        new_entry.pop("command", None)
        new_entry["arguments"] = args
        new_entry["file"] = str(src)
        cleaned_db.append(new_entry)
        label = f"{rel}{' [SDK]' if sdk_mode else ''}"
        targets.append((src, label))

    targets.sort(key=lambda item: item[1])
    return cleaned_db, targets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build",
        required=True,
        type=Path,
        help="CMake build directory with compile_commands.json",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=max(1, min(4, os.cpu_count() or 2)),
        help="Parallel workers",
    )
    parser.add_argument("--clang-tidy", default=None, help="Explicit clang-tidy binary")
    parser.add_argument(
        "--scope",
        choices=("hardened", "all"),
        default="hardened",
        help="Translation unit scope",
    )
    parser.add_argument(
        "--files",
        nargs="*",
        default=[],
        help="Optional subset of source files or directories",
    )
    args = parser.parse_args(argv)

    root = _repo_root()
    config_file = root / ".clang-tidy"
    if not config_file.is_file():
        raise SystemExit(f"Missing {config_file}")

    db_path = args.build / "compile_commands.json"
    if not db_path.is_file():
        raise SystemExit(
            f"Missing {db_path} (configure CMake with -DCMAKE_EXPORT_COMPILE_COMMANDS=ON)"
        )

    raw_db = json.loads(db_path.read_text(encoding="utf-8"))
    cleaned_db, targets = _audited_entries(raw_db, root, args.files, args.scope)
    if not targets:
        raise SystemExit(
            "No audited C++ translation units matched in compile_commands.json"
        )

    tidy_bin = _find_clang_tidy(args.clang_tidy)

    with tempfile.TemporaryDirectory(prefix="spz-tidy-") as tmpdir:
        tmp_db = Path(tmpdir) / "compile_commands.json"
        tmp_db.write_text(json.dumps(cleaned_db, indent=2), encoding="utf-8")

        def run_one(item: tuple[Path, str]) -> tuple[str, int, str]:
            src, label = item
            cmd = [
                tidy_bin,
                "-p",
                tmpdir,
                f"--config-file={config_file}",
                "--warnings-as-errors=*",
                "--quiet",
                "--extra-arg=-Wno-unknown-warning-option",
                "--extra-arg=-Wno-float-conversion",
                "--extra-arg=-Wno-overlength-strings",
                str(src),
            ]
            proc = subprocess.run(
                cmd, cwd=root, capture_output=True, text=True, check=False
            )
            combined = (proc.stdout or "") + (proc.stderr or "")
            return label, proc.returncode, combined

        failures: list[tuple[str, int, str]] = []
        done = 0
        total = len(targets)
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, args.jobs)
        ) as pool:
            futures = [pool.submit(run_one, item) for item in targets]
            for fut in concurrent.futures.as_completed(futures):
                done += 1
                label, rc, output = fut.result()
                if rc != 0:
                    failures.append((label, rc, output))
                    print(f"[{done}/{total}] FAIL {label}", flush=True)
                elif done % 10 == 0 or done == total:
                    print(f"[{done}/{total}] clean ({label})", flush=True)

    if failures:
        failures.sort(key=lambda item: item[0])
        for label, rc, output in failures:
            print(f"[FAIL] {label} (exit {rc})", file=sys.stderr)
            if output.strip():
                print(output.rstrip(), file=sys.stderr)
        print(
            f"clang-tidy failed on {len(failures)}/{len(targets)} translation units",
            file=sys.stderr,
        )
        return 1

    print(f"[PASS] clang-tidy checked {len(targets)} translation units (0 diagnostics)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
