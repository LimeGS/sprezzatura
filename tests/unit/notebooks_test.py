"""Validate structure, Python syntax, Colab metadata, README index, and CLI usage of notebooks/."""

from __future__ import annotations

import ast
import builtins
import hashlib
import io
import json
import posixpath
import re
import symtable
import tokenize
import unittest
from pathlib import Path


def _find_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "AGENTS.md").is_file() and (parent / "CMakeLists.txt").is_file():
            return parent
    raise RuntimeError("Could not locate repository root")


ROOT = _find_root()
NOTEBOOKS_DIR = ROOT / "notebooks"

EXPECTED_ROOT_NOTEBOOKS = {
    "prepared_cpu.ipynb": "870085b309bd1f2e0c6fdc18555e58756b08f7402ca26ebecb1347bcafc760c3",
    "prepared_mesh.ipynb": "2678a74f3e0e08e0e794e5ec788ffcbae2097685f269e1e343faf8986213b8af",
}

EXPECTED_COLAB_NOTEBOOKS = (
    "00_end_to_end/01_full_scroll_pipeline.ipynb",
    "00_end_to_end/02_single_volume_run_and_resume.ipynb",
    "01_inference/01_fibres_ridge_and_qual.ipynb",
    "01_inference/02_winding_surface_scroll.ipynb",
    "01_inference/03_tiled_models_lasagna_and_arrival.ipynb",
    "02_field/01_prepare_observations_and_constraints.ipynb",
    "02_field/02_coarse_and_fine_solvers_gpu_cpu.ipynb",
    "02_field/03_scroll_tiles_merge_and_global_sweeps.ipynb",
    "02_field/04_spiral_calibration_and_field_correction.ipynb",
    "03_surfaces/01_mesh_and_slab_extraction.ipynb",
    "03_surfaces/02_spiral_turns_ranges_stitch_and_splice.ipynb",
    "03_surfaces/03_charts_topology_and_handle_cutting.ipynb",
    "04_flattening_and_export/01_flattening_lscm_slim_and_spiral.ipynb",
    "04_flattening_and_export/02_render_tifxyz_sheets_and_uvw.ipynb",
    "04_flattening_and_export/03_surface_audit_pyramids_and_atlas.ipynb",
)


def _workflow_commands() -> tuple[set[str], set[str], set[str]]:
    wf_src = (ROOT / "apps/native/workflow.cpp").read_text(encoding="utf-8")
    top = set()
    for block in re.findall(r"\{([^{}]+)\}", wf_src):
        for name in re.findall(r'"([a-z][a-z0-9-]+)"', block):
            top.add(name)
    for m in re.finditer(r'command\s*==\s*"([a-z][a-z0-9-]+)"', wf_src):
        top.add(m.group(1))
    top.update({"prepared", "scroll", "wfrows"})

    scroll_m = re.search(r"scroll_commands\{([^}]+)\}", wf_src)
    scroll_cmds = (
        set(re.findall(r'"([a-z][a-z0-9-]+)"', scroll_m.group(1)))
        if scroll_m
        else set()
    )

    prep_m = re.search(r"if\s*\(prepared\s*&&([^)]+)\)", wf_src)
    prep_cmds = (
        set(re.findall(r'"([a-z][a-z0-9-]+)"', prep_m.group(1))) if prep_m else set()
    )
    prep_cmds.update({"verify", "resume"})
    return top, scroll_cmds, prep_cmds


def _extract_spz_invocations(tree: ast.AST) -> list[list[str]]:
    found: list[list[str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.List) and node.elts:
            first = node.elts[0]
            if isinstance(first, ast.Name) and first.id == "SPREZZATURA_BIN":
                args: list[str] = []
                for elt in node.elts[1:]:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        args.append(elt.value)
                    else:
                        break
                if args:
                    found.append(args)
    return found


class NotebooksCollectionTest(unittest.TestCase):
    def test_expected_files_exist_and_root_notebooks_unchanged(self) -> None:
        actual = sorted(
            p.relative_to(NOTEBOOKS_DIR).as_posix()
            for p in NOTEBOOKS_DIR.rglob("*.ipynb")
        )
        expected = sorted(
            list(EXPECTED_ROOT_NOTEBOOKS) + list(EXPECTED_COLAB_NOTEBOOKS)
        )
        self.assertEqual(actual, expected)

        for name, expected_sha in EXPECTED_ROOT_NOTEBOOKS.items():
            digest = hashlib.sha256((NOTEBOOKS_DIR / name).read_bytes()).hexdigest()
            self.assertEqual(digest, expected_sha, f"Modified locked notebook {name}")

    def test_readme_links_every_notebook(self) -> None:
        readme_text = (NOTEBOOKS_DIR / "README.md").read_text(encoding="utf-8")
        for rel in list(EXPECTED_ROOT_NOTEBOOKS) + list(EXPECTED_COLAB_NOTEBOOKS):
            self.assertIn(
                f"]({rel})",
                readme_text,
                f"notebooks/README.md missing relative link to {rel}",
            )
        for rel in EXPECTED_COLAB_NOTEBOOKS:
            badge_url = f"https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/{rel}"
            self.assertIn(
                badge_url,
                readme_text,
                f"notebooks/README.md missing Colab badge for {rel}",
            )

    def test_notebook_schema_ast_and_cli_commands(self) -> None:
        top_cmds, scroll_cmds, prep_cmds = _workflow_commands()

        for rel in list(EXPECTED_ROOT_NOTEBOOKS) + list(EXPECTED_COLAB_NOTEBOOKS):
            path = NOTEBOOKS_DIR / rel
            raw = path.read_text(encoding="utf-8")
            nb = json.loads(raw)
            self.assertEqual(nb.get("nbformat"), 4, rel)
            self.assertGreaterEqual(nb.get("nbformat_minor", 0), 5, rel)
            self.assertEqual(
                nb.get("metadata", {}).get("kernelspec", {}).get("language"),
                "python",
                rel,
            )

            cells = nb.get("cells", [])
            self.assertGreater(len(cells), 0, rel)
            seen_ids: set[str] = set()
            is_colab = rel in EXPECTED_COLAB_NOTEBOOKS
            has_form = False
            all_md: list[str] = []
            all_code: list[str] = []

            for idx, cell in enumerate(cells):
                cid = cell.get("id", "")
                self.assertTrue(
                    isinstance(cid, str) and cid, f"{rel} cell {idx} missing id"
                )
                self.assertNotIn(cid, seen_ids, f"{rel} duplicate cell id {cid!r}")
                seen_ids.add(cid)
                src = "".join(cell.get("source", []))
                if cell["cell_type"] == "markdown":
                    all_md.append(src)
                elif cell["cell_type"] == "code":
                    all_code.append(src)
                    self.assertEqual(
                        cell.get("outputs"), [], f"{rel}:{cid} must have empty outputs"
                    )
                    self.assertIsNone(
                        cell.get("execution_count"),
                        f"{rel}:{cid} execution_count must be None",
                    )
                    for ln in src.splitlines():
                        self.assertFalse(
                            ln.lstrip().startswith(("!", "%")),
                            f"{rel}:{cid} uses IPython magic {ln!r}; use pure Python subprocess helpers",
                        )
                    tree = ast.parse(src, filename=f"{rel}:{cid}")
                    for argv in _extract_spz_invocations(tree):
                        cmd = argv[0]
                        self.assertIn(
                            cmd, top_cmds, f"{rel}:{cid} unknown CLI subcommand {cmd!r}"
                        )
                        if cmd == "scroll" and len(argv) > 1:
                            self.assertIn(
                                argv[1],
                                scroll_cmds,
                                f"{rel}:{cid} unknown scroll subcommand {argv[1]!r}",
                            )
                        elif cmd == "prepared" and len(argv) > 1:
                            self.assertIn(
                                argv[1],
                                prep_cmds,
                                f"{rel}:{cid} unknown prepared subcommand {argv[1]!r}",
                            )
                    if cell.get("metadata", {}).get("cellView") == "form":
                        has_form = True
                        self.assertIn("# @title", src, f"{rel}:{cid} missing # @title")
                        self.assertIn("# @param", src, f"{rel}:{cid} missing # @param")

            if is_colab:
                md_joined = "\n".join(all_md)
                code_joined = "\n".join(all_code)
                for archived in ("components/core", "components/cli"):
                    self.assertNotIn(archived, code_joined, rel)
                expected_badge = f"https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/{rel}"
                self.assertIn(
                    expected_badge,
                    md_joined,
                    f"{rel} missing exact Open-in-Colab badge",
                )
                self.assertTrue(has_form, f"{rel} missing Colab form cell")
                self.assertIn(
                    "SYNTHETIC_SMOKE",
                    code_joined,
                    f"{rel} missing SYNTHETIC_SMOKE toggle",
                )

    def test_colab_documentation_structure_and_links(self) -> None:
        link_re = re.compile(r"\]\(([^)\s]+)\)")

        def check_links(rel_file: str, base_dir: str, text: str) -> None:
            in_fence = False
            for raw in text.splitlines():
                s = raw.strip()
                if s.startswith(("```", "~~~")):
                    in_fence = not in_fence
                    continue
                if in_fence:
                    continue
                for m in link_re.finditer(raw):
                    href = m.group(1)
                    if href.startswith(("http://", "https://", "#")):
                        continue
                    target = posixpath.normpath(
                        posixpath.join(base_dir, href.split("#", 1)[0])
                    )
                    self.assertTrue(
                        (ROOT / target).exists(),
                        f"Broken relative link in {rel_file}: {href!r} -> {target!r}",
                    )

        readme_text = (NOTEBOOKS_DIR / "README.md").read_text(encoding="utf-8")
        check_links("notebooks/README.md", "notebooks", readme_text)

        for rel in EXPECTED_COLAB_NOTEBOOKS:
            nb = json.loads((NOTEBOOKS_DIR / rel).read_text(encoding="utf-8"))
            cells = nb["cells"]
            self.assertEqual(
                cells[0]["cell_type"], "markdown", f"{rel} must start with markdown"
            )
            self.assertEqual(
                cells[0]["id"], "overview", f"{rel} first cell id must be 'overview'"
            )
            md_cells = [c for c in cells if c["cell_type"] == "markdown"]
            self.assertGreaterEqual(
                len(md_cells), 4, f"{rel} must have >= 4 markdown cells"
            )

            for idx, cell in enumerate(cells):
                if cell["cell_type"] == "code":
                    self.assertGreater(
                        idx, 0, f"{rel}:{cell['id']} missing preceding markdown cell"
                    )
                    self.assertEqual(
                        cells[idx - 1]["cell_type"],
                        "markdown",
                        f"{rel}:{cell['id']} must be preceded by markdown",
                    )

            overview_src = "".join(cells[0]["source"])
            self.assertIn(
                "| --- |", overview_src, f"{rel}:overview missing I/O or stage table"
            )
            self.assertIn(
                "(../../docs/",
                overview_src,
                f"{rel}:overview missing ../../docs/ links",
            )

            rel_dir = (NOTEBOOKS_DIR / rel).parent.relative_to(ROOT).as_posix()
            for cell in md_cells:
                check_links(f"{rel}:{cell['id']}", rel_dir, "".join(cell["source"]))

    def test_asd_ste100_controlled_english(self) -> None:
        banned_re = re.compile(
            r"\b(?:as appropriate|whenever possible|if necessary|try to|make sure|ensure|"
            r"utilize|leverage|orchestrate|prior to|subsequent to|in order to|"
            r"properly|correctly|efficiently|quickly|instantly|cleanly|gracefully|"
            r"seamlessly|easily|simply|reasonable|scalable|optimized|best practices|"
            r"user-friendly|high performance|sufficient|adequate|seamless|"
            r"production-ready|deep dive|super|and/or|via|cf|vs|etc)\b|"
            r"\b(?:e\.g\.|i\.e\.)",
            re.IGNORECASE,
        )
        contraction_re = re.compile(
            r"\b(?:don't|doesn't|didn't|isn't|aren't|wasn't|weren't|can't|couldn't|"
            r"won't|wouldn't|shouldn't|haven't|hasn't|hadn't|it's|that's|there's|"
            r"here's|what's|you'll|we'll|they'll|you're|we're|they're|let's)\b",
            re.IGNORECASE,
        )
        note_imperative_re = re.compile(
            r"^(?:>?\s*\*\*NOTE:\*\*\s*)(?:Do not|Never|Run|Set|Select|Check|Use|Inspect|"
            r"Open|Verify|Confirm|Enter|Click|Compare|Remove|Create|MUST\b)",
            re.IGNORECASE,
        )

        def strip_prose(line: str) -> str:
            line = re.sub(r"\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)", " ", line)
            line = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)
            line = re.sub(r"`[^`]*`", " CODE ", line)
            line = re.sub(r"\$[^$]*\$", " MATH ", line)
            return line

        def check_markdown(label: str, text: str) -> None:
            in_fence = False
            para_lines: list[str] = []

            def flush_para() -> None:
                if not para_lines:
                    return
                joined = " ".join(para_lines)
                sents = [s for s in re.split(r"(?<=[.!?])\s+", joined) if s.strip()]
                self.assertLessEqual(
                    len(sents),
                    6,
                    f"{label}: paragraph exceeds 6 sentences ({len(sents)}): {joined[:120]}",
                )
                para_lines.clear()

            for ln_no, raw in enumerate(text.splitlines(), 1):
                s = raw.strip()
                if s.startswith(("```", "~~~")):
                    flush_para()
                    in_fence = not in_fence
                    continue
                if in_fence:
                    continue
                if not s or s.startswith(("#", "|", "---", "[![")):
                    flush_para()
                    if s.startswith(("|", "#")):
                        cleaned = strip_prose(s)
                        self.assertIsNone(
                            banned_re.search(cleaned),
                            f"{label}:L{ln_no} unapproved term in {s}",
                        )
                        self.assertIsNone(
                            contraction_re.search(cleaned),
                            f"{label}:L{ln_no} contraction in {s}",
                        )
                    continue
                self.assertIsNone(
                    note_imperative_re.match(s),
                    f"{label}:L{ln_no} imperative NOTE breaks STE 5.5: {s}",
                )
                is_proc = bool(re.match(r"^\d+\.\s+", s))
                if is_proc or s.startswith(("- ", "* ", "> ")):
                    flush_para()
                else:
                    para_lines.append(strip_prose(s))
                cleaned = strip_prose(re.sub(r"^(?:\d+\.\s+|[-*>]\s+)", "", s))
                self.assertNotIn(
                    ";", cleaned, f"{label}:L{ln_no} semicolon in prose: {s}"
                )
                self.assertIsNone(
                    contraction_re.search(cleaned),
                    f"{label}:L{ln_no} contraction in {s}",
                )
                self.assertIsNone(
                    banned_re.search(cleaned),
                    f"{label}:L{ln_no} unapproved term in {s}",
                )
                limit = 20 if is_proc else 25
                for sent in re.split(r"(?<=[.!?])\s+", cleaned):
                    words = [
                        w
                        for w in sent.split()
                        if re.search(r"[A-Za-z0-9]", w) and w not in {"CODE", "MATH"}
                    ]
                    self.assertLessEqual(
                        len(words),
                        limit,
                        f"{label}:L{ln_no} sentence has {len(words)} words (limit {limit}): {sent}",
                    )
            flush_para()

        def check_code_comments(label: str, src: str) -> None:
            tokens = tokenize.generate_tokens(io.StringIO(src).readline)
            for tok in tokens:
                if tok.type != tokenize.COMMENT:
                    continue
                comment = tok.string[1:].strip()
                if not comment or comment.startswith(
                    (
                        "@title",
                        "@param",
                        "@markdown",
                        "noqa",
                        "type:",
                        "pylint:",
                        "-",
                        "=",
                    )
                ):
                    continue
                is_proc = bool(re.match(r"^\d+\.\s+", comment))
                cleaned = strip_prose(
                    re.sub(r"https?://\S+", "URL", re.sub(r"^\d+\.\s+", "", comment))
                )
                self.assertNotIn(
                    ";",
                    cleaned,
                    f"{label}:L{tok.start[0]} semicolon in comment: {comment}",
                )
                self.assertIsNone(
                    contraction_re.search(cleaned),
                    f"{label}:L{tok.start[0]} contraction in comment: {comment}",
                )
                self.assertIsNone(
                    banned_re.search(cleaned),
                    f"{label}:L{tok.start[0]} unapproved term in comment: {comment}",
                )
                limit = 20 if is_proc else 25
                for sent in re.split(r"(?<=[.!?])\s+", cleaned):
                    words = [
                        w
                        for w in sent.split()
                        if re.search(r"[A-Za-z0-9]", w)
                        and w not in {"CODE", "MATH", "URL"}
                    ]
                    self.assertLessEqual(
                        len(words),
                        limit,
                        f"{label}:L{tok.start[0]} comment sentence has {len(words)} words (limit {limit}): {sent}",
                    )

        check_markdown(
            "notebooks/README.md",
            (NOTEBOOKS_DIR / "README.md").read_text(encoding="utf-8"),
        )
        for rel in EXPECTED_COLAB_NOTEBOOKS:
            nb = json.loads((NOTEBOOKS_DIR / rel).read_text(encoding="utf-8"))
            for cell in nb["cells"]:
                src = "".join(cell["source"])
                if cell["cell_type"] == "markdown":
                    check_markdown(f"{rel}:{cell['id']}", src)
                elif cell["cell_type"] == "code":
                    check_code_comments(f"{rel}:{cell['id']}", src)

    def test_colab_notebooks_resolve_all_global_names(self) -> None:
        builtin_names = set(dir(builtins)) | {
            "__doc__",
            "__file__",
            "__name__",
            "__package__",
        }

        def walk_table(
            tbl: symtable.SymbolTable,
            top_defined: set[str],
            enclosing_defs: set[str],
            missing: set[str],
        ) -> None:
            local_defs = set(enclosing_defs)
            for sym in tbl.get_symbols():
                if (
                    sym.is_assigned()
                    or sym.is_imported()
                    or sym.is_parameter()
                    or sym.is_namespace()
                ):
                    local_defs.add(sym.get_name())
            for sym in tbl.get_symbols():
                name = sym.get_name()
                if (
                    sym.is_referenced()
                    and sym.is_global()
                    and name not in top_defined
                    and name not in local_defs
                    and name not in builtin_names
                ):
                    missing.add(name)
            child_enclosing = (
                enclosing_defs if tbl.get_type() == "class" else local_defs
            )
            for child in tbl.get_children():
                walk_table(child, top_defined, child_enclosing, missing)

        for rel in EXPECTED_COLAB_NOTEBOOKS:
            nb = json.loads((NOTEBOOKS_DIR / rel).read_text(encoding="utf-8"))
            code = "\n\n".join(
                "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
            )
            top = symtable.symtable(code, rel, "exec")
            top_defined = {
                sym.get_name()
                for sym in top.get_symbols()
                if sym.is_assigned() or sym.is_imported() or sym.is_namespace()
            }
            missing: set[str] = set()
            walk_table(top, top_defined, top_defined, missing)
            self.assertEqual(
                sorted(missing),
                [],
                f"{rel} references undefined global names: {sorted(missing)}",
            )


if __name__ == "__main__":
    unittest.main()
