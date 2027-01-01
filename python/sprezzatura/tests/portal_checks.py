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
        for flag in ("--help", "--version", "--engine", "--native-iterations"):
            self.assertIn(flag, (DOCS / "ref/commands.md").read_text())

        variables = set()
        for directory in ("apps/native", "engine/src", "python/sprezzatura/src"):
            for path in (root / directory).rglob("*"):
                if path.suffix in {".cu", ".cpp", ".hpp", ".py", ".h"}:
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


if __name__ == "__main__":
    unittest.main()
