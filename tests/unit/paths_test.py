"""Verify repo-relative file references across headers, build files, CI, and tools."""

from __future__ import annotations

import importlib.util
import posixpath
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


def _find_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "AGENTS.md").is_file() and (parent / "CMakeLists.txt").is_file():
            return parent
    raise RuntimeError("Could not locate repository root")


ROOT = _find_root()

PREFIXES = (
    "engine",
    "apps",
    "python",
    "providers",
    "components",
    "lean-verification",
    "studio",
    "tests",
    "tools",
    "docs",
    "records",
    "benchmarks",
    "deploy",
    "fixtures",
    "schemas",
    "notebooks",
    "provenance",
    ".github",
)
PATH_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s\"'`(=,:;@])|(?<=\$\{PROJECT_SOURCE_DIR\}/)|"
    r"(?<=\$\{CMAKE_SOURCE_DIR\}/)|(?<=\$GITHUB_WORKSPACE/)|"
    r"(?<=\$\{GITHUB_WORKSPACE\}/)|(?<=\$\{\{ github\.workspace \}\}/))"
    r"((?:\.\./)*(?:"
    + "|".join(re.escape(p) for p in PREFIXES)
    + r")/[A-Za-z0-9_.+-]+(?:/[A-Za-z0-9_.+-]+)*)"
)
IGNORE_SEGMENTS = ("/.venv/", "/dist/", "/node_modules/", "studio/deploy/candidate/")
IGNORE_EXACT = {
    "build/docs",
    "build/site",
    "docs/reference",
}


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(name, None)
    return mod


def _tracked_set() -> set[str]:
    raw = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z"])
    return {p.decode("utf-8") for p in raw.split(b"\0") if p}


def _workflow_line_bases(lines: list[str]) -> list[str]:
    """Track effective working-directory per line of a GitHub Actions workflow."""
    bases: list[str] = []
    job_base = ""
    step_base: str | None = None
    in_steps = False
    subshell_base: str | None = None
    in_run = False
    run_indent = 0
    for line in lines:
        stripped = line.strip()
        indent = len(line) - len(line.lstrip(" "))
        if stripped and not stripped.startswith("#"):
            if re.match(r"^[a-z0-9_-]+:$", stripped) and indent == 2:
                job_base = ""
                step_base = None
                in_steps = False
                in_run = False
                subshell_base = None
            elif indent == 4 and stripped == "steps:":
                in_steps = True
            elif in_steps and indent == 6 and stripped.startswith("- "):
                step_base = None
                in_run = False
                subshell_base = None
            m_wd = re.match(r"working-directory:\s*(\S+)", stripped)
            if m_wd:
                if in_steps:
                    step_base = m_wd.group(1)
                else:
                    job_base = m_wd.group(1)
            if (
                in_run
                and indent <= run_indent
                and not stripped.startswith("|")
                and not stripped.startswith(">")
            ):
                in_run = False
                subshell_base = None
            if re.match(r"(?:-\s+)?run:\s*", stripped):
                in_run = True
                run_indent = indent
                subshell_base = None
            if in_run:
                m_cd = re.search(r"\bcd\s+([A-Za-z0-9_./-]+)", stripped)
                if m_cd and "(" in stripped and ")" not in stripped:
                    subshell_base = m_cd.group(1)
                elif m_cd and "(" in stripped and ")" in stripped:
                    # Single-line subshell like `(cd components/cli && ...)`
                    subshell_base = m_cd.group(1)
                if subshell_base and ")" in stripped and "(" not in stripped:
                    bases.append(subshell_base)
                    subshell_base = None
                    continue
        bases.append(
            subshell_base or (step_base if step_base is not None else job_base)
        )
        if in_run and "(" in stripped and ")" in stripped and subshell_base:
            subshell_base = None
    return bases


class RepoPathsTest(unittest.TestCase):
    def test_axiom_audit_requires_prior_reference_recovery(self):
        workflow = ROOT / ".github/workflows/lean-pilot.yml"
        read_text = Path.read_text
        lines = read_text(workflow).splitlines()
        audit = next(
            i for i, line in enumerate(lines) if "scripts/check_axioms.py" in line
        )
        prepare = next(i for i, line in enumerate(lines) if "--prepare-core" in line)
        lines.insert(prepare, lines.pop(audit))

        def reordered(path, *args, **kwargs):
            return (
                "\n".join(lines)
                if path == workflow
                else read_text(path, *args, **kwargs)
            )

        with (
            patch.object(Path, "read_text", reordered),
            self.assertRaisesRegex(
                AssertionError, "lean-pilot.yml:.*prepare Core first"
            ),
        ):
            self.test_build_and_ci_paths_exist()

    def test_header_guide_links_exist(self) -> None:
        missing = []
        for header in sorted((ROOT / "engine/include/wf").glob("*.hpp")):
            for line_no, line in enumerate(
                header.read_text(encoding="utf-8").splitlines(), 1
            ):
                m = re.search(r"///\s*Guide:\s*(\S+)", line)
                if m:
                    rel = m.group(1)
                    if not (ROOT / rel).is_file():
                        missing.append(f"{header.relative_to(ROOT)}:{line_no}: {rel}")
        self.assertEqual(missing, [], "\n".join(missing))

    def test_build_and_ci_paths_exist(self) -> None:
        tracked = _tracked_set()
        sources = _load_module(ROOT / "tools/repo/sources.py", "_spz_source_paths")
        self.assertIn("field_store.py", sources.core_modules())
        archived = {"components/core/" + p for p in sources.core_python()}
        archived.update(str(Path(p).parent) for p in list(archived))
        dirs = {str(a.as_posix()) for p in tracked for a in Path(p).parents}
        files: list[Path] = [
            ROOT / "Makefile",
            ROOT / "CMakeLists.txt",
            ROOT / "apps/native/Dockerfile",
            ROOT / ".github/actions/runner-guard/action.yml",
        ]
        files.extend(sorted((ROOT / ".github/workflows").glob("*.y*ml")))
        for base in ("engine", "apps"):
            if (ROOT / base).is_dir():
                files.extend(sorted((ROOT / base).rglob("CMakeLists.txt")))
                files.extend(sorted((ROOT / base).rglob("*.cmake")))
        missing = []
        for f in files:
            if not f.is_file():
                continue
            rel_f = f.relative_to(ROOT).as_posix()
            lines = f.read_text(encoding="utf-8").splitlines()
            is_workflow = f.parent == ROOT / ".github/workflows"
            bases = _workflow_line_bases(lines) if is_workflow else [""] * len(lines)
            core_prepared = False
            for line_no, (line, base) in enumerate(zip(lines, bases), 1):
                stripped = line.lstrip()
                if stripped.startswith("#"):
                    continue
                if is_workflow and re.match(r"^  [\w-]+:$", line):
                    core_prepared = False
                if is_workflow and (
                    stripped.startswith("make core-reference ")
                    or stripped
                    == "python -I ../../tools/repo/sources.py --prepare-core"
                ):
                    core_prepared = True
                if f.name == "Dockerfile" and not stripped.startswith(
                    ("COPY ", "ADD ")
                ):
                    continue
                for m in PATH_RE.finditer(line):
                    cand = m.group(1).rstrip(".,:;)")
                    prefix = line[: m.start()]
                    is_root_anchored = prefix.endswith(
                        (
                            "$GITHUB_WORKSPACE/",
                            "${GITHUB_WORKSPACE}/",
                            "${{ github.workspace }}/",
                            "${PROJECT_SOURCE_DIR}/",
                            "${CMAKE_SOURCE_DIR}/",
                        )
                    )
                    is_wd_decl = stripped.startswith("working-directory:") or (
                        bool(re.search(r"\bcd\s+" + re.escape(cand), stripped))
                    )
                    resolved = (
                        posixpath.normpath(posixpath.join(base, cand))
                        if (
                            (base and not is_wd_decl and not is_root_anchored)
                            or cand.startswith("../")
                        )
                        else cand
                    )
                    if resolved in IGNORE_EXACT or any(
                        seg in resolved for seg in IGNORE_SEGMENTS
                    ):
                        continue
                    if f.name == "Dockerfile" and m.end() == len(line.rstrip()):
                        continue
                    if is_workflow and resolved in archived and resolved not in dirs:
                        self.assertTrue(
                            core_prepared, f"{rel_f}:{line_no}: prepare Core first"
                        )
                        continue
                    if (
                        resolved not in tracked
                        and resolved not in dirs
                        and not (ROOT / resolved).exists()
                    ):
                        missing.append(f"{rel_f}:{line_no}: {cand} -> {resolved}")
        self.assertEqual(missing, [], "\n".join(missing))

    def test_checker_and_qualification_scripts_exist(self) -> None:
        check_path = ROOT / "tools/repo/check.py"
        check_mod = _load_module(check_path, "_spz_check_paths")
        for key, argv in check_mod.commands(None, None, None).items():
            for arg in argv:
                if arg.startswith(("tools/", "tests/", "engine/")):
                    self.assertTrue(
                        (ROOT / arg).exists(), f"check.commands()[{key}]: missing {arg}"
                    )
        qual_path = ROOT / "tools/qualification/qualification.py"
        qual_mod = _load_module(qual_path, "_spz_qual_paths")
        for key, rel in qual_mod.FIELD_SUITES.items():
            self.assertTrue(
                (ROOT / rel).is_file(), f"FIELD_SUITES[{key}]: missing {rel}"
            )


if __name__ == "__main__":
    unittest.main()
