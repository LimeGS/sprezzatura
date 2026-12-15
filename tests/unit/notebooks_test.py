"""Validate structure, Python syntax, Colab metadata, README index, and CLI usage of notebooks/."""

from __future__ import annotations

import ast
import hashlib
import json
import re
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
    scroll_cmds = set(re.findall(r'"([a-z][a-z0-9-]+)"', scroll_m.group(1))) if scroll_m else set()

    prep_m = re.search(r"if\s*\(prepared\s*&&([^)]+)\)", wf_src)
    prep_cmds = set(re.findall(r'"([a-z][a-z0-9-]+)"', prep_m.group(1))) if prep_m else set()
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
        expected = sorted(list(EXPECTED_ROOT_NOTEBOOKS) + list(EXPECTED_COLAB_NOTEBOOKS))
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
            badge_url = (
                f"https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/{rel}"
            )
            self.assertIn(badge_url, readme_text, f"notebooks/README.md missing Colab badge for {rel}")

    def test_notebook_schema_ast_and_cli_commands(self) -> None:
        top_cmds, scroll_cmds, prep_cmds = _workflow_commands()

        for rel in list(EXPECTED_ROOT_NOTEBOOKS) + list(EXPECTED_COLAB_NOTEBOOKS):
            path = NOTEBOOKS_DIR / rel
            raw = path.read_text(encoding="utf-8")
            nb = json.loads(raw)
            self.assertEqual(nb.get("nbformat"), 4, rel)
            self.assertGreaterEqual(nb.get("nbformat_minor", 0), 5, rel)
            self.assertEqual(nb.get("metadata", {}).get("kernelspec", {}).get("language"), "python", rel)

            cells = nb.get("cells", [])
            self.assertGreater(len(cells), 0, rel)
            seen_ids: set[str] = set()
            is_colab = rel in EXPECTED_COLAB_NOTEBOOKS
            has_form = False
            all_md: list[str] = []
            all_code: list[str] = []

            for idx, cell in enumerate(cells):
                cid = cell.get("id", "")
                self.assertTrue(isinstance(cid, str) and cid, f"{rel} cell {idx} missing id")
                self.assertNotIn(cid, seen_ids, f"{rel} duplicate cell id {cid!r}")
                seen_ids.add(cid)
                src = "".join(cell.get("source", []))
                if cell["cell_type"] == "markdown":
                    all_md.append(src)
                elif cell["cell_type"] == "code":
                    all_code.append(src)
                    self.assertEqual(cell.get("outputs"), [], f"{rel}:{cid} must have empty outputs")
                    self.assertIsNone(cell.get("execution_count"), f"{rel}:{cid} execution_count must be None")
                    for ln in src.splitlines():
                        self.assertFalse(
                            ln.lstrip().startswith(("!", "%")),
                            f"{rel}:{cid} uses IPython magic {ln!r}; use pure Python subprocess helpers",
                        )
                    tree = ast.parse(src, filename=f"{rel}:{cid}")
                    for argv in _extract_spz_invocations(tree):
                        cmd = argv[0]
                        self.assertIn(cmd, top_cmds, f"{rel}:{cid} unknown CLI subcommand {cmd!r}")
                        if cmd == "scroll" and len(argv) > 1:
                            self.assertIn(argv[1], scroll_cmds, f"{rel}:{cid} unknown scroll subcommand {argv[1]!r}")
                        elif cmd == "prepared" and len(argv) > 1:
                            self.assertIn(argv[1], prep_cmds, f"{rel}:{cid} unknown prepared subcommand {argv[1]!r}")
                    if cell.get("metadata", {}).get("cellView") == "form":
                        has_form = True
                        self.assertIn("# @title", src, f"{rel}:{cid} missing # @title")
                        self.assertIn("# @param", src, f"{rel}:{cid} missing # @param")

            if is_colab:
                md_joined = "\n".join(all_md)
                code_joined = "\n".join(all_code)
                expected_badge = (
                    f"https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/{rel}"
                )
                self.assertIn(expected_badge, md_joined, f"{rel} missing exact Open-in-Colab badge")
                self.assertTrue(has_form, f"{rel} missing Colab form cell")
                self.assertIn("SYNTHETIC_SMOKE", code_joined, f"{rel} missing SYNTHETIC_SMOKE toggle")


if __name__ == "__main__":
    unittest.main()
