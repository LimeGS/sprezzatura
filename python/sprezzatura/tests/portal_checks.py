"""Check the portal using standard Python only, without importing native code."""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from xml.etree import ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs_tools"))
import generate_reference as portal
import recipe_options
import surface_options
import volume_options
from command_options import resolve
from real_ct_preview import check_output, illustrate

DOCS = portal.ROOT / "docs"


class ReferenceChecks(unittest.TestCase):
    def setUp(self) -> None:
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name) / "ref"
        self.root.mkdir()
        self.data = json.loads(portal.CATALOGUE.read_text())
        for row in self.data["commands"]:
            guide = Path(row["guide"]).relative_to("docs")
            self.assertTrue((DOCS / guide).is_file())
            dest = self.root.parent / guide
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.touch()

    def test_catalogue_and_signatures(self) -> None:
        commands = portal.command_pages(self.root, self.data)
        modules = portal.python_pages(self.root, "https://example.invalid/")
        sdk = (self.root / modules["sprezzatura.commands"]).read_text()
        self.assertEqual(len(commands), len(self.data["commands"]))
        for row in self.data["commands"]:
            words = row["command"]
            text = (self.root / commands[" ".join(words)]).read_text()
            self.assertIn("## " + portal.ident("_".join(words)) + "\n", sdk)
            for option in row["options"]:
                self.assertIn(portal.literal("--" + option), text)
        self.assertIn("resume-to", (self.root / commands["wfrows"]).read_text())
        for name, condition in (
            ("logs", "exactly one"),
            ("worker", "only with `--queue`"),
            ("mesh", "also supply `--level`"),
            ("plan", "five inline options"),
        ):
            self.assertIn(condition, (self.root / commands[name]).read_text())
        self.assertIn(
            "def solve_field(", (self.root / modules["sprezzatura.field"]).read_text()
        )
        self.assertIn(
            "## Reconstruction",
            (self.root / modules["sprezzatura.science"]).read_text(),
        )

    def test_parser_and_environment_inventory(self) -> None:
        root = portal.ROOT
        rows = self.data["commands"]
        catalogue = {flag for row in rows for flag in row["options"]}
        parser = (root / "apps/native/workflow.cpp").read_text()
        flags = set(re.findall(r'"--([a-z][a-z0-9-]+)"', parser))
        for match in re.finditer(
            r'for\s*\(\s*std::string\s+\w+\s*:\s*\{([^}]+)\}\s*\)\s*if\s*\(\s*args\.has\("--"\+',
            parser,
            re.DOTALL,
        ):
            flags.update(re.findall(r'"([a-z][a-z0-9-]+)"', match.group(1)))
        non_catalogue = {"help", "version", "engine", "native-iterations"}
        self.assertTrue(non_catalogue <= flags)
        self.assertEqual(catalogue, flags - non_catalogue)
        commands_doc = (DOCS / "ref/commands.md").read_text()
        for flag in sorted(non_catalogue):
            self.assertIn(f"--{flag}", commands_doc)

        variables = set()
        for directory in (
            "apps/native",
            "engine/src",
            "engine/backends/cuda",
            "python/sprezzatura/src",
        ):
            for path in (root / directory).rglob("*"):
                if path.suffix in {".cu", ".cuh", ".cpp", ".hpp", ".py", ".h"}:
                    variables.update(
                        re.findall(
                            r'"((?:SPREZZATURA_|WF_|STUDIO_ENGINE_|CUDA_VISIBLE_|HF_TOKEN|HUGGING_FACE_HUB_TOKEN|PATH)[A-Z_0-9]*)"',
                            path.read_text(),
                        )
                    )
        document = (DOCS / "ref/environment.md").read_text()
        self.assertEqual(
            variables, set(re.findall(r"^\| `([A-Z0-9_]+)`", document, re.MULTILINE))
        )

    def test_catalogue_choices_and_defaults(self) -> None:
        for row in self.data["commands"]:
            name = " ".join(row["command"])
            options = row["options"]
            inline = "config" in options and "source" in options
            for flag, spec in options.items():
                with self.subTest(command=name, option=flag):
                    domain, default, _ = resolve(name, flag, inline, spec)
                    for choice in spec.get("enum", []):
                        self.assertIn(f"`{choice}`", domain)
                    if "default" not in spec:
                        continue
                    # A later condition can narrow the default, e.g. the CPU batch.
                    actual = default.partition(", ")[0].strip("`")
                    expected = spec["default"]
                    if isinstance(expected, (float, int)):
                        self.assertEqual(float(actual), expected)
                    else:
                        self.assertEqual(actual, expected)

    def test_reader_coverage(self) -> None:
        for row in self.data["commands"]:
            if row["command"] == ["plan"]:
                del row["options"]["config"]
        with self.assertRaisesRegex(ValueError, "Unexpected native recipe readers"):
            portal.command_pages(self.root, self.data)

    def test_inline_option_parity(self) -> None:
        added = json.loads(portal.CATALOGUE.read_text())
        for row in added["commands"]:
            if row["command"] == ["plan"]:
                row["options"]["unexpected-inline"] = {
                    "type": "string",
                    "required": False,
                }
        with self.assertRaisesRegex(ValueError, "Unexpected inline controls on plan"):
            portal.command_pages(self.root, added)

        removed = json.loads(portal.CATALOGUE.read_text())
        for row in removed["commands"]:
            if row["command"] == ["plan"]:
                del row["options"]["slab-cells"]
        with self.assertRaisesRegex(ValueError, "Unexpected inline controls on plan"):
            portal.command_pages(self.root, removed)

    def test_missing_guide(self) -> None:
        self.data["commands"][0]["guide"] = "docs/absent.md"
        with self.assertRaisesRegex(ValueError, "Missing guide"):
            portal.command_pages(self.root, self.data)

    def test_invalid_command(self) -> None:
        self.data["commands"][0]["command"] = ["../escape"]
        with self.assertRaisesRegex(ValueError, "Invalid command"):
            portal.command_pages(self.root, self.data)

    def test_navigation(self) -> None:
        for invalid in [[], ["other.md"], ["a.md", "a.md"]]:
            with self.assertRaisesRegex(ValueError, "Navigation"):
                portal.check_navigation([{"Group": invalid}], {"a.md"})

    def test_stage_structure(self) -> None:
        stages = [p for p in (DOCS / "pipeline").glob("*.md") if p.name != "README.md"]
        self.assertEqual(len(stages), 9)
        overview = (DOCS / "pipeline" / "README.md").read_text()
        for stage in stages:
            text = stage.read_text()
            headings = re.findall(r"^## (.+)$", text, re.MULTILINE)
            self.assertEqual(
                headings,
                [
                    "Inputs and outputs",
                    "How it works",
                    "Procedure",
                    "Variants",
                    "Check and recover",
                ],
                stage,
            )
            method = text.split("## How it works\n", 1)[1].split("## Procedure\n", 1)[0]
            explanation, _, example = method.partition("### Worked example\n")
            self.assertTrue(explanation.strip(), stage)
            self.assertTrue(example.strip(), stage)
            self.assertIn(
                f"({stage.name}#how-it-works)",
                overview,
                stage,
            )

    def test_visual_exercises(self) -> None:
        lab = json.loads((DOCS / "notebooks/patch.ipynb").read_bytes())
        stages = sorted(
            (DOCS / "pipeline").glob("*.md"),
            key=lambda p: p.read_text().splitlines()[0],
        )
        stages = [s for s in stages if s.name != "README.md"]
        cells = lab["cells"][1:]
        self.assertEqual(len(cells), 2 * len(stages))
        for i, stage in enumerate(stages):
            with self.subTest(stage=stage.stem):
                intro, code = cells[i * 2 : i * 2 + 2]
                self.assertEqual(intro["id"], stage.stem)
                self.assertEqual(code["cell_type"], "code")
                guide = stage.read_text()
                figure = f"../assets/pipeline/{stage.stem}.svg"
                self.assertIn(f"]({figure})", guide)
                self.assertIn(
                    f"[Test step {i + 1:02}](../notebooks/patch.ipynb)", guide
                )
                image = ElementTree.parse(stage.parent / figure)
                for label in ("INPUT", "METHOD", "EXPECTED", "FAILURE"):
                    self.assertIn(label, " ".join(image.getroot().itertext()))
                # Each cell must work with just the standard library in a fresh interpreter.
                result = subprocess.run(
                    [sys.executable, "-I", "-S", "-"],
                    check=False,
                    input="".join(code["source"]),
                    text=True,
                    capture_output=True,
                    cwd=self.root,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(result.stdout.startswith(f"{i + 1:02} "))

    def test_notebook_previews(self) -> None:
        repo = "https://github.com/LimeGS/sprezzatura/blob/" + "a" * 40 + "/"
        docs = self.root.parent
        source = DOCS / "notebooks"
        shutil.copytree(source, docs / "notebooks")
        for folder in ("pipeline", "developers"):
            shutil.copytree(DOCS / folder, docs / folder)
        (self.root / "sdk.md").write_text("")
        # Reproduce the repository URLs from the C++ staging pass.
        for path in [docs / "notebooks/README.md", *(docs / "pipeline").glob("*.md")]:
            path.write_text(path.read_text().replace("](../../", "](" + repo))
        extra = docs / "notebooks/real-ct-run.ipynb"
        extra.write_text("{}")
        with self.assertRaisesRegex(ValueError, "private notebook"):
            portal.notebook_pages(docs, repo)
        extra.unlink()
        pages = portal.notebook_pages(docs, repo)
        self.assertEqual(len(pages), 10)
        for name in pages:
            page = docs / name
            download = page.with_suffix(".ipynb")
            self.assertIn(f'href="../{download.name}" download', page.read_text())
            self.assertIn(f"]({page.name})", (docs / "notebooks/README.md").read_text())
            if page.stem[0].isdigit():
                self.assertIn("Open in Colab", page.read_text())
        lab = (docs / "notebooks/patch.md").read_text()
        real = (docs / "notebooks/real-ct.md").read_text()
        for stage in (docs / "pipeline").glob("*.md"):
            if stage.name != "README.md":
                self.assertIn("patch.md#" + stage.stem, stage.read_text())
                self.assertIn("{#" + stage.stem + "}", lab)
                self.assertIn("real-ct.md#" + stage.stem, stage.read_text())
                self.assertIn("{#" + stage.stem + "}", real)
                marker = f'<div data-ct-stage="{stage.stem}"></div>'
                self.assertEqual(stage.read_text().count(marker), 1)
                self.assertEqual(real.count(marker), 1)

    def test_private_ct_source(self) -> None:
        notebook = json.loads((DOCS / "notebooks/real-ct.ipynb").read_bytes())
        cells = notebook["cells"]
        self.assertEqual(len(cells), 20)
        self.assertEqual(cells[0]["id"], "setup")
        for intro, cell in zip(cells[::2], cells[1::2], strict=True):
            self.assertNotIn("attachments", intro)
            self.assertEqual(cell["id"], intro["id"] + "-run")
            self.assertEqual(cell["outputs"], [])
            self.assertIsNone(cell["execution_count"])
            ast.parse("".join(cell["source"]))
        self.assertEqual(
            {cell["id"] for cell in cells[2::2]},
            {p.stem for p in (DOCS / "pipeline").glob("*.md") if p.name != "README.md"},
        )

    def test_private_figure_slots(self) -> None:
        site = self.root
        with self.assertRaisesRegex(ValueError, "original site"):
            check_output(site / "run", site)
        with self.assertRaisesRegex(ValueError, "outside Git"):
            check_output(DOCS / "private-test", None)
        (site / "assets").mkdir()
        pages = [site / "pipeline/field", site / "notebooks/real-ct"]
        for page in pages:
            page.mkdir(parents=True)
            (page / "index.html").write_text('<div data-ct-stage="field"></div>')
        with self.assertRaisesRegex(ValueError, "Invalid figure"):
            illustrate(site, "field", b"not an image")
        signature = b"\x89PNG\r\n\x1a\n"
        illustrate(site, "field", signature)
        for page in pages:
            self.assertIn("ct-field.png", (page / "index.html").read_text())
        with self.assertRaisesRegex(ValueError, "slot"):
            illustrate(site, "field", signature)

    def test_example_syntax(self) -> None:
        fence = re.compile(
            r"^( *)```(python|json|sh|bash)\n(.*?)^\1```[ \t]*$",
            re.MULTILINE | re.DOTALL,
        )
        for page in DOCS.rglob("*.md"):
            for match in fence.finditer(page.read_text()):
                indent, language, source = match.groups()
                if indent:
                    source = textwrap.dedent(source)
                line = match.string.count("\n", 0, match.start()) + 1
                with self.subTest(page=page, language=language, line=line):
                    if language == "python":
                        ast.parse(source, filename=str(page))
                    elif language == "json":
                        json.loads(source)
                    else:
                        check = subprocess.run(
                            ["bash", "-n"],
                            check=False,
                            input=source,
                            text=True,
                            capture_output=True,
                        )
                        self.assertEqual(check.returncode, 0, check.stderr)

    def test_operator_terminology(self) -> None:
        ambiguous = re.compile(
            r"\b(obviously|simply|probably|looks good|physically verified by the solver|winding map)\b",
            re.IGNORECASE,
        )
        for section in ("operator", "advanced", "pipeline", "troubleshooting"):
            for page in (DOCS / section).glob("*.md"):
                prose = re.sub(
                    r"```.*?```|`[^`]*`", "", page.read_text(), flags=re.DOTALL
                )
                self.assertNotRegex(prose, ambiguous, str(page))

    @staticmethod
    def _cpp_brace_keys(text: str, marker: str) -> set[str]:
        idx = text.index(marker)
        start = text.index("{", idx)
        depth = 0
        for pos in range(start, len(text)):
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
                if depth == 0:
                    return set(re.findall(r'"([^"]+)"', text[start : pos + 1]))
        raise AssertionError(f"Unclosed initializer list after {marker!r}")

    def test_cpp_parser_key_parity(self) -> None:
        root = portal.ROOT

        # 1. engine/src/workflow/sheet_extract.cpp -> surface_options.EXTRACTION
        se = (root / "engine/src/workflow/sheet_extract.cpp").read_text()
        extraction = set(surface_options.EXTRACTION.keys())
        se_checks = [
            ("extract-sheet", "", 'check_keys(cfg,\n               {"schema"'),
            (
                "phase_calibration",
                "phase_calibration.",
                'check_keys(pc,\n                       {"enabled"',
            ),
            (
                "phase_calibration.anchors",
                "phase_calibration.anchors[].",
                'check_keys(item, {"xyz"',
            ),
            (
                "sheet_lock",
                "sheet_lock.",
                'check_keys(sl,\n                       {"enabled"',
            ),
            ("fibre_align", "fibre_align.", 'check_keys(fa, {"align_weight"'),
            (
                "material_fit",
                "material_fit.",
                'check_keys(m, {"iterations", "max_shift_px"',
            ),
            ("turn_metric", "turn_metric.", 'check_keys(m, {"iterations", "limit"'),
        ]
        for label, prefix, marker in se_checks:
            with self.subTest(source="sheet_extract.cpp", section=label):
                expected = {prefix + k for k in self._cpp_brace_keys(se, marker)}
                missing = sorted(expected - extraction)
                self.assertEqual(
                    missing,
                    [],
                    f"Undocumented keys in sheet_extract.cpp ({label}): {missing}",
                )

        # 2. engine/src/workflow/recipe.cpp -> recipe_options.RECIPE
        rc = (root / "engine/src/workflow/recipe.cpp").read_text()
        recipe = set(recipe_options.RECIPE.keys())
        rc_checks = [
            ("root", "", 'keys(input,{"schema","frame","grid","map_grid"'),
            (
                "solver",
                "solver.",
                'keys(j,{"device","dtype","rtol","maxiter","preconditioner","mode"',
            ),
            ("surface", "surface.", 'keys(j,{"level","pitch_um"'),
            ("surface.recover_cut", "surface.recover_cut.", 'keys(cut,{"head"'),
            ("surface.sheet_lock", "surface.sheet_lock.", 'keys(sl,{"enabled"'),
            (
                "surface.fibre_align",
                "surface.fibre_align.",
                'keys(fa,{"align_weight"',
            ),
            ("surface.spiral", "surface.spiral.", 'keys(spec,{"umbilicus"'),
            ("merge", "merge.", 'keys(j,{"tiles","overlap"'),
            ("merge.tiles[]", "merge.tiles[].", 'keys(it,{"lo","field","mask"'),
            (
                "merge.prior_grid",
                "merge.prior_grid.",
                'keys(j.at("prior_grid")',
            ),
            ("grid", "grid.", 'keys(g,{"origin_xyz"'),
            ("map_grid", "map_grid.", 'keys(m,{"origin_xyz"'),
            ("ct_grid", "ct_grid.", 'keys(input.at("ct_grid")'),
            (
                "observations",
                "observations.",
                'keys(j,{"target","weights","observed"',
            ),
            ("presence", "presence.", 'keys(p,{"probability","validity"'),
            ("lasagna", "lasagna.", 'keys(p,{"grad_mag"'),
            (
                "winding",
                "winding.",
                'keys(j,{"probability","normal","phase","sign"',
            ),
            (
                "winding_tiles[]",
                "winding_tiles[].",
                'keys(j,{"probability","normal","phase","lo"',
            ),
            ("fibres (pairs)", "fibres.", 'keys(f,{"fibre_pairs"'),
            ("fibres (afv)", "fibres.", 'keys(f,{"afv"'),
            ("fibres (qual)", "fibres.", 'keys(f,{"qual"'),
            (
                "fibres.winding",
                "fibres.winding.",
                'keys(w,{"probability","phase","embedding","feather"',
            ),
            (
                "ct_pitch.ct_grid",
                "ct_pitch.ct_grid.",
                'keys(cp.at("ct_grid")',
            ),
        ]
        for label, prefix, marker in rc_checks:
            with self.subTest(source="recipe.cpp", section=label):
                expected = {prefix + k for k in self._cpp_brace_keys(rc, marker)}
                missing = sorted(expected - recipe)
                self.assertEqual(
                    missing,
                    [],
                    f"Undocumented keys in recipe.cpp ({label}): {missing}",
                )

        # 3. apps/native/workflow.cpp (inline_document + expand_inline) -> recipe_options.INLINE
        wf = (root / "apps/native/workflow.cpp").read_text()
        inline_doc = set(recipe_options.INLINE.keys())
        inline_body = wf[wf.index("Json inline_document(") : wf.index("Recipe recipe(")]
        inline_flags = set(re.findall(r'"--([a-z][a-z0-9-]+)"', inline_body))
        for match in re.finditer(r"for \(std::string k:\{([^}]+)\}\)", inline_body):
            inline_flags.update(re.findall(r'"([^"]+)"', match.group(1)))
        missing_inline = sorted(inline_flags - inline_doc)
        self.assertEqual(
            missing_inline,
            [],
            f"Undocumented inline_document options in workflow.cpp: {missing_inline}",
        )

        expand_body = wf[
            wf.index("wf::flow::expand_inline(") : wf.index("#ifndef SPREZZATURA_SDK")
        ]
        expand_keys: set[str] = set()
        for match in re.finditer(
            r"std::set<std::string> (?:strings|flags)\{([^}]+)\}", expand_body
        ):
            expand_keys.update(re.findall(r'"([^"]+)"', match.group(1)))
        missing_expand = sorted(expand_keys - inline_doc)
        self.assertEqual(
            missing_expand,
            [],
            f"Undocumented expand_inline keys in workflow.cpp: {missing_expand}",
        )

        # 4. prepare_grid.cpp, sweeps.cpp, scroll.cpp -> volume_options.VOLUME
        pg = (root / "engine/src/workflow/prepare_grid.cpp").read_text()
        prepare_doc = set(volume_options.VOLUME["scroll prepare"].keys())
        for label, prefix, marker in (
            (
                "root",
                "",
                'keys(j,{"schema","frame","calibration","sheet_step","grid","solver",\n                "ct"',
            ),
            ("grid", "grid.", 'keys(g,{"shape_zyx","origin_xyz","spacing_xyz"}'),
        ):
            with self.subTest(source="prepare_grid.cpp", section=label):
                expected = {prefix + k for k in self._cpp_brace_keys(pg, marker)}
                missing = sorted(expected - prepare_doc)
                self.assertEqual(
                    missing,
                    [],
                    f"Undocumented keys in prepare_grid.cpp ({label}): {missing}",
                )

        sw = (root / "engine/src/workflow/sweeps.cpp").read_text()
        solve_doc = set(volume_options.VOLUME["scroll solve"].keys())
        for label, prefix, marker in (
            (
                "root",
                "",
                'keys(j,{"schema","frame","calibration","sheet_step","grid","observations"',
            ),
            ("solver", "solver.", 'keys(s,{"method","device","workers"'),
            ("grid", "grid.", 'keys(g,{"shape_zyx","origin_xyz","spacing_xyz"}'),
            (
                "observations",
                "observations.",
                'keys(obs,{"target","weights","observed"}',
            ),
        ):
            with self.subTest(source="sweeps.cpp", section=label):
                expected = {prefix + k for k in self._cpp_brace_keys(sw, marker)}
                missing = sorted(expected - solve_doc)
                self.assertEqual(
                    missing,
                    [],
                    f"Undocumented keys in sweeps.cpp ({label}): {missing}",
                )

        sc = (root / "engine/src/workflow/scroll.cpp").read_text()
        sc_root = self._cpp_brace_keys(sc, 'keys(input, {"schema","shape_zyx"')
        for cmd in ("scroll tiles", "scroll plan"):
            with self.subTest(source="scroll.cpp", command=cmd):
                missing = sorted(sc_root - set(volume_options.VOLUME[cmd].keys()))
                self.assertEqual(
                    missing,
                    [],
                    f"Undocumented scroll.cpp root keys in {cmd}: {missing}",
                )

    def test_format_inventory(self) -> None:
        root = portal.ROOT
        formats_path = DOCS / "ref/formats.md"
        formats_text = formats_path.read_text()

        # Verify active binary format tokens and pipeline schemas from C++ appear in docs/ref/formats.md.
        cpp_text = "\n".join(
            path.read_text(errors="ignore")
            for directory in ("engine/include", "engine/src", "apps/native")
            for path in (root / directory).rglob("*")
            if path.suffix in {".h", ".hpp", ".cpp", ".cu"}
        )
        binary_tokens = set(re.findall(r'"(WFROWS1|SPZ[A-Z0-9]+1)(?:\\0)?"', cpp_text))
        self.assertTrue(
            {"WFROWS1", "SPZOBS1", "SPZFIBR1", "SPZPAIR1"} <= binary_tokens,
            f"Unexpected binary format tokens in C++: {sorted(binary_tokens)}",
        )
        missing_binary = sorted(t for t in binary_tokens if t not in formats_text)
        self.assertEqual(
            missing_binary,
            [],
            f"Binary formats missing from docs/ref/formats.md: {missing_binary}",
        )

        active_schemas = {
            "sprezzatura-events-v1",
            "sprezzatura-sheet-extract-v1",
            "sprezzatura-phase-lattice-v1",
        }
        for schema in sorted(active_schemas):
            self.assertIn(
                f'"{schema}"',
                cpp_text,
                f"Expected active schema {schema} in C++ sources",
            )
            self.assertIn(
                schema,
                formats_text,
                f"Active schema {schema} missing from docs/ref/formats.md",
            )

        # Verify every internal link in docs/ref/formats.md resolves to an existing file.
        for target in re.findall(r"\]\(([^)#]+)(?:#[^)]+)?\)", formats_text):
            if target.startswith(("http://", "https://")):
                continue
            resolved = (formats_path.parent / target).resolve()
            self.assertTrue(
                resolved.is_file(),
                f"Broken link in docs/ref/formats.md: {target} -> {resolved}",
            )

    def test_mcp_docs_generator(self) -> None:
        import generate_mcp_docs as mcp_docs

        cpp_text = mcp_docs.MCP_SOURCE.read_text(encoding="utf-8")
        schemas = mcp_docs.parse_schemas(cpp_text)
        tools = mcp_docs.parse_tools(cpp_text)
        self.assertEqual(len(tools), 70)

        counts: dict[str, int] = {}
        for tool in tools:
            counts[tool.family] = counts.get(tool.family, 0) + 1
            self.assertIn(tool.kind, schemas)
        self.assertEqual(list(counts.values()), [6, 8, 13, 5, 13, 25])

        self.assertEqual(schemas["doctor"], mcp_docs.ToolSchema((), ()))
        self.assertEqual(
            schemas["run"],
            mcp_docs.ToolSchema(("config", "output"), ("until", "iterations")),
        )
        self.assertEqual(
            schemas["logs"],
            mcp_docs.ToolSchema(
                (),
                (
                    "output",
                    "log",
                    "level",
                    "attempt",
                    "stage",
                    "component",
                    "json",
                    "heartbeats",
                ),
            ),
        )
        self.assertEqual(
            schemas["decimate_obj"],
            mcp_docs.ToolSchema(("input", "factor", "output"), ()),
        )

        self.assertEqual(mcp_docs.main(["--check"]), 0)

        with tempfile.TemporaryDirectory() as tmp:
            stale = Path(tmp) / "native-mcp.md"
            original = mcp_docs.DOC_PATH.read_text(encoding="utf-8")
            stale.write_text(
                original.replace("| `splice-turns` |", "| `stale-tool` |", 1),
                encoding="utf-8",
            )
            self.assertEqual(mcp_docs.main(["--check"], doc_path=stale), 1)
            self.assertEqual(mcp_docs.main([], doc_path=stale), 0)
            self.assertEqual(mcp_docs.main(["--check"], doc_path=stale), 0)
            self.assertEqual(stale.read_text(encoding="utf-8"), original)

    @staticmethod
    def _parse_workflow_jobs(yaml_text: str) -> dict[str, dict[str, object]]:
        """Extract top-level jobs, runs-on, and timeout-minutes using stdlib only."""
        jobs: dict[str, dict[str, object]] = {}
        in_jobs = False
        current_job: str | None = None
        for raw_line in yaml_text.splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            indent = len(raw_line) - len(raw_line.lstrip(" "))
            if indent == 0:
                in_jobs = stripped == "jobs:"
                current_job = None
                continue
            if not in_jobs:
                continue
            if indent == 2 and stripped.endswith(":"):
                current_job = stripped[:-1].strip()
                jobs[current_job] = {"runs_on": None, "timeout_minutes": None}
                continue
            if indent == 4 and current_job is not None:
                key, sep, value = stripped.partition(":")
                if not sep:
                    continue
                clean_val = value.split("#", 1)[0].strip()
                if key == "runs-on":
                    jobs[current_job]["runs_on"] = clean_val
                elif key == "timeout-minutes":
                    jobs[current_job]["timeout_minutes"] = int(clean_val)
        return jobs

    @classmethod
    def _check_ci_doc_parity(
        cls,
        ci_fast_text: str,
        migration_text: str,
        gpu_qual_text: str,
        ci_runner_doc: str,
        qualification_doc: str,
    ) -> None:
        number_words = {
            1: "one",
            2: "two",
            3: "three",
            4: "four",
            5: "five",
            6: "six",
            7: "seven",
            8: "eight",
            9: "nine",
            10: "ten",
        }

        fast_jobs = cls._parse_workflow_jobs(ci_fast_text)
        if not fast_jobs:
            raise AssertionError("No jobs parsed from .github/workflows/ci-fast.yml")
        fast_timeouts = [
            t
            for job in fast_jobs.values()
            if isinstance((t := job["timeout_minutes"]), int)
        ]
        if len(fast_timeouts) != len(fast_jobs):
            raise AssertionError("Every job in ci-fast.yml must define timeout-minutes")
        fast_max_timeout = max(fast_timeouts)

        migration_jobs = cls._parse_workflow_jobs(migration_text)
        linux_migration_jobs = [
            name
            for name, job in migration_jobs.items()
            if job["runs_on"] == "ubuntu-latest"
        ]
        if not linux_migration_jobs:
            raise AssertionError(
                "No ubuntu-latest Linux jobs parsed from .github/workflows/migration.yml"
            )

        # Verify SPREZZATURA_CI_READY gating scope in workflows.
        if "SPREZZATURA_CI_READY" in ci_fast_text:
            raise AssertionError("ci-fast.yml must not reference SPREZZATURA_CI_READY")
        if "SPREZZATURA_CI_READY" in migration_text:
            raise AssertionError(
                "migration.yml must not reference SPREZZATURA_CI_READY"
            )
        if "SPREZZATURA_CI_READY" not in gpu_qual_text:
            raise AssertionError(
                "gpu-qualification.yml must reference SPREZZATURA_CI_READY"
            )

        # 1. Verify docs/migration/ci-runner.md parity.
        for job_name in fast_jobs:
            if f"`{job_name}`" not in ci_runner_doc:
                raise AssertionError(
                    f"Fast CI job `{job_name}` missing from docs/migration/ci-runner.md"
                )
        for job_name in linux_migration_jobs:
            if f"`{job_name}`" not in ci_runner_doc:
                raise AssertionError(
                    f"Linux migration job `{job_name}` missing from docs/migration/ci-runner.md"
                )

        linux_count = len(linux_migration_jobs)
        count_word = number_words.get(linux_count, str(linux_count))
        linux_count_pattern = re.compile(
            rf"\b(?:{linux_count}|{re.escape(count_word)})\s+Linux\s+(?:jobs|suites)\b",
            re.IGNORECASE,
        )
        if not linux_count_pattern.search(ci_runner_doc):
            raise AssertionError(
                f"docs/migration/ci-runner.md must document {linux_count} ({count_word}) Linux jobs"
            )
        for other_num, other_word in number_words.items():
            if other_num == linux_count:
                continue
            stale_count = re.compile(
                rf"\b(?:{other_num}|{re.escape(other_word)})\s+Linux\s+(?:jobs|suites)\b",
                re.IGNORECASE,
            )
            if stale_count.search(ci_runner_doc):
                raise AssertionError(
                    f"docs/migration/ci-runner.md cites stale Linux job count ({other_num}/{other_word}); expected {linux_count}"
                )

        fast_timeout_pattern = re.compile(
            rf"\b{fast_max_timeout}(?:-minute|\s+minutes?)\b"
        )
        if not fast_timeout_pattern.search(ci_runner_doc):
            raise AssertionError(
                f"docs/migration/ci-runner.md must document the {fast_max_timeout}-minute Fast CI maximum timeout"
            )

        # Verify SPREZZATURA_CI_READY is scoped to gpu-qualification.yml in ci-runner.md.
        ready_paragraphs = [
            para
            for para in re.split(r"\n\s*\n", ci_runner_doc)
            if "SPREZZATURA_CI_READY" in para
        ]
        if not ready_paragraphs:
            raise AssertionError(
                "docs/migration/ci-runner.md must document SPREZZATURA_CI_READY"
            )
        if not any("gpu-qualification.yml" in para for para in ready_paragraphs):
            raise AssertionError(
                "docs/migration/ci-runner.md must scope SPREZZATURA_CI_READY to gpu-qualification.yml"
            )
        stale_gating_patterns = (
            r"automatic\s+jobs\s+require\s+the\s+value\s+`?true`?",
            r"suspend\s+new\s+full\s+suites,\s+set\s+`?SPREZZATURA_CI_READY`?",
            r"enable\s+automatic\s+jobs.*SPREZZATURA_CI_READY",
        )
        for pattern in stale_gating_patterns:
            if re.search(pattern, ci_runner_doc, re.IGNORECASE | re.DOTALL):
                raise AssertionError(
                    f"docs/migration/ci-runner.md contains stale SPREZZATURA_CI_READY gating claim: {pattern}"
                )

        # 2. Verify docs/migration/qualification.md Incremental CI parity.
        if "## Incremental CI" not in qualification_doc:
            raise AssertionError(
                "Missing '## Incremental CI' section in docs/migration/qualification.md"
            )
        inc_section = qualification_doc.split("## Incremental CI", 1)[1]
        local_match = re.search(r"^\|\s*Local\s*\|.*$", inc_section, re.MULTILINE)
        fast_match = re.search(r"^\|\s*Fast\s*\|.*$", inc_section, re.MULTILINE)
        if not local_match or not fast_match:
            raise AssertionError(
                "Missing Local or Fast row in docs/migration/qualification.md Incremental CI table"
            )
        local_row = local_match.group(0)
        fast_row = fast_match.group(0)

        for target in ("make install-hooks", "make check-local"):
            if f"`{target}`" not in local_row:
                raise AssertionError(
                    f"Local row in docs/migration/qualification.md must include `{target}`"
                )
        for job_name in fast_jobs:
            if f"`{job_name}`" not in fast_row:
                raise AssertionError(
                    f"Fast row in docs/migration/qualification.md missing job `{job_name}`"
                )
        if not fast_timeout_pattern.search(fast_row):
            raise AssertionError(
                f"Fast row in docs/migration/qualification.md must cite the {fast_max_timeout}-minute maximum job timeout"
            )
        prose_after_table = inc_section.split(fast_row, 1)[1]
        if not fast_timeout_pattern.search(prose_after_table):
            raise AssertionError(
                f"Incremental CI prose in docs/migration/qualification.md must cite the {fast_max_timeout}-minute maximum job timeout"
            )

    def test_ci_workflow_doc_parity(self) -> None:
        root = portal.ROOT
        workflows = root / ".github/workflows"
        ci_fast = (workflows / "ci-fast.yml").read_text(encoding="utf-8")
        migration = (workflows / "migration.yml").read_text(encoding="utf-8")
        gpu_qual = (workflows / "gpu-qualification.yml").read_text(encoding="utf-8")
        ci_runner = (DOCS / "migration/ci-runner.md").read_text(encoding="utf-8")
        qualification = (DOCS / "migration/qualification.md").read_text(
            encoding="utf-8"
        )

        # Positive check against the repository.
        self._check_ci_doc_parity(
            ci_fast, migration, gpu_qual, ci_runner, qualification
        )

        # Negative checks: altering a documented job name, timeout, job count, or gating rule must fail.
        with (
            self.subTest(case="missing_fast_job_in_qualification"),
            self.assertRaisesRegex(AssertionError, "python-lint"),
        ):
            self._check_ci_doc_parity(
                ci_fast,
                migration,
                gpu_qual,
                ci_runner,
                qualification.replace("`python-lint`", "`lint-renamed`"),
            )

        with (
            self.subTest(case="mismatched_fast_timeout_in_qualification"),
            self.assertRaisesRegex(AssertionError, "30-minute"),
        ):
            self._check_ci_doc_parity(
                ci_fast,
                migration,
                gpu_qual,
                ci_runner,
                qualification.replace("30-minute", "15-minute"),
            )

        with (
            self.subTest(case="mismatched_fast_timeout_in_workflow"),
            self.assertRaisesRegex(AssertionError, "45-minute"),
        ):
            self._check_ci_doc_parity(
                ci_fast.replace("timeout-minutes: 30", "timeout-minutes: 45", 1),
                migration,
                gpu_qual,
                ci_runner,
                qualification,
            )

        with (
            self.subTest(case="stale_linux_job_count"),
            self.assertRaisesRegex(AssertionError, "Linux job"),
        ):
            self._check_ci_doc_parity(
                ci_fast,
                migration,
                gpu_qual,
                ci_runner.replace("five Linux jobs", "seven Linux jobs"),
                qualification,
            )

        with (
            self.subTest(case="altered_gating_scope"),
            self.assertRaisesRegex(AssertionError, "SPREZZATURA_CI_READY"),
        ):
            self._check_ci_doc_parity(
                ci_fast,
                migration,
                gpu_qual,
                ci_runner.replace("gpu-qualification.yml", "migration.yml"),
                qualification,
            )

    def test_native_worker_parity(self) -> None:
        root = portal.ROOT
        worker_cpp = (root / "apps/native/worker.cpp").read_text(encoding="utf-8")
        worker_doc = (DOCS / "ref/native-worker.md").read_text(encoding="utf-8")

        assignment_keys = self._cpp_brace_keys(
            worker_cpp, 'static const Names keys{"schema"'
        )
        self.assertTrue(assignment_keys)
        missing_keys = sorted(
            key for key in assignment_keys if f"`{key}`" not in worker_doc
        )
        self.assertEqual(
            missing_keys,
            [],
            f"Undocumented worker assignment keys in docs/ref/native-worker.md: {missing_keys}",
        )

        manifests = self._cpp_brace_keys(
            worker_cpp, 'for (const char* file : {"RUN.json"'
        )
        self.assertIn("EVALUATION.json", manifests)
        missing_manifests = sorted(name for name in manifests if name not in worker_doc)
        self.assertEqual(
            missing_manifests,
            [],
            f"Undocumented worker manifests in docs/ref/native-worker.md: {missing_manifests}",
        )

        core_commands = self._cpp_brace_keys(
            worker_cpp, 'static const Names allowed{"run"'
        )
        self.assertIn("consensus", core_commands)
        missing_commands = sorted(
            cmd for cmd in core_commands if f"`{cmd}`" not in worker_doc
        )
        self.assertEqual(
            missing_commands,
            [],
            f"Undocumented worker commands in docs/ref/native-worker.md: {missing_commands}",
        )

        self.assertNotIn(
            "winding-field",
            worker_doc,
            "docs/ref/native-worker.md must not claim winding-field is accepted",
        )


if __name__ == "__main__":
    unittest.main()
