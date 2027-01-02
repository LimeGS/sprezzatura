"""Build CLI and Python reference pages in a disposable, preprocessed site tree."""

from __future__ import annotations

import argparse
import ast
import html
import json
import re
import sys
import textwrap
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from command_use import STAGES, USE
from generate_commands import CATALOGUE, MODULE, ROOT, ident
from parameter_reference import (
    command_index,
    option_sections,
    recipe_tables,
    stage_links,
    validate_names,
)

Row = dict[str, Any]
Function = ast.FunctionDef | ast.AsyncFunctionDef


def literal(value: object) -> str:
    text = value if isinstance(value, str) else json.dumps(value)
    return "<code>" + html.escape(text).replace("|", "&#124;") + "</code>"


def signature(node: Function) -> str:
    result = f"def {node.name}({ast.unparse(node.args)})"
    if node.returns:
        result += f" -> {ast.unparse(node.returns)}"
    if isinstance(node, ast.AsyncFunctionDef):
        result = "async " + result
    return result


def python_pages(root: Path, repo: str) -> dict[str, str]:
    directory = root / "modules"
    directory.mkdir()
    index: dict[str, str] = {}
    for path in sorted(MODULE.parent.glob("*.py")):
        if path.name.startswith("_") and path.name != "__init__.py":
            continue
        module = ast.parse(path.read_text(encoding="utf-8"))
        package = path.name == "__init__.py"
        name = "sprezzatura" if package else f"sprezzatura.{path.stem}"
        source = repo + path.relative_to(ROOT).as_posix()
        file = f"modules/{'package' if package else path.stem}.md"
        index[name] = file
        lines = [
            f"# {name}",
            f"[Source]({source}) · [Python index](../python.md) · [SDK guide](../../developers/python.md)",
        ]
        for node in module.body:
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name == alias.asname or path.stem in {
                        "scroll",
                        "surfaces",
                    }:
                        lines.append(
                            f"Re-export from {literal(node.module)} · {literal(alias.asname or alias.name)}"
                        )
                continue
            if not isinstance(node, (Function, ast.ClassDef)) or node.name.startswith(
                "_"
            ):
                continue
            lines.append(f"## {node.name}")
            lines.append(f"[Declaration]({source}#L{node.lineno})")
            if isinstance(node, ast.ClassDef):
                fields = [
                    ast.unparse(child)
                    for child in node.body
                    if isinstance(child, ast.AnnAssign)
                    and isinstance(child.target, ast.Name)
                    and not child.target.id.startswith("_")
                ]
                if fields:
                    lines.append("```python\n" + "\n".join(fields) + "\n```")
                methods = [
                    child
                    for child in node.body
                    if isinstance(child, Function)
                    and (not child.name.startswith("_") or child.name == "__init__")
                ]
                if doc := ast.get_docstring(node):
                    lines.append(literal(doc))
            else:
                methods = [node]
            for method in methods:
                if method != node:
                    lines.append(f"### {node.name}.{method.name}")
                decorators = "".join(
                    "@" + ast.unparse(d) + "\n" for d in method.decorator_list
                )
                lines.append(f"```python\n{decorators}{signature(method)}\n```")
                if doc := ast.get_docstring(method):
                    lines.append("<pre>" + html.escape(doc) + "</pre>")
        (root / file).write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    return index


def example(command: str, options: dict[str, Row]) -> str:
    """Show argument spelling only. The linked guide owns input and resume rules."""
    if command == "wfrows":
        return "sprezzatura wfrows inspect problem.rows"
    values = {
        "config": "recipe.json",
        "output": "job",
        "source": "ct.npy",
        "provider": "/absolute/path/to/provider",
        "checkpoint": "/absolute/path/to/model.pt",
        "model": "winding-surface",
        "input": "surface.obj",
        "factor": "4",
        "component": "render",
        "tool": "get_project",
        "root": "queue",
        "ct": "ct.npy",
        "voxel-um": "1.0",
        "run": "whole_scroll",
        "levels": "auto:5",
    }
    if command == "verify-tifxyz":
        values["source"] = "job/render/data/tifxyz"
    if command == "scroll solve":
        values["config"] = "grid/complete/solve.json"
    if command == "winding":
        values["output"] = "plan"
    if command == "scroll run":
        values["config"] = "volume.json"
    extra = {
        "monitor": {"output": "job", "once": None},
        "logs": {"output": "job"},
        "report": {"output": "job"},
        "worker": {"assignment": "first.json"},
        "remote call": {"file": "request.json"},
        "reconstruct": {"until": "field"},
        "benchmark": {"seconds": "30", "stages": "field,mesh,slim"},
        "scroll whole-solve": {
            "compact-dir": "whole_scroll/compact_obs",
            "ct-voxel-um": "7.91",
        },
    }.get(command, {})
    args = ["sprezzatura", command]
    for key, spec in options.items():
        if spec["required"] or key == "config" or key in extra:
            args.append("--" + key)
            if spec["type"] != "flag":
                args.append(str(extra[key] if key in extra else values[key]))
    if command in {"winding", "fibres"}:
        args.insert(0, 'SPREZZATURA_NN_CHECKPOINT_SHA256="${PIN:?}"')
    return " ".join(args)


def command_pages(root: Path, data: Row) -> dict[str, str]:
    validate_names(data)
    directory = root / "cli"
    directory.mkdir()
    index: dict[str, str] = {}
    functions = {
        node.name
        for node in ast.parse(MODULE.read_text()).body
        if isinstance(node, Function)
    }
    for entry in sorted(data["commands"], key=lambda row: row["command"]):
        words = entry["command"]
        if not words or not all(re.fullmatch("[a-z][a-z0-9-]*", w) for w in words):
            raise ValueError(f"Invalid command words {words}")
        command = " ".join(words)
        file = f"cli/{'-'.join(words)}.md"
        if file in index.values():
            raise ValueError(f"Duplicate command path {file}")
        index[command] = file
        guide = Path(entry["guide"]).relative_to("docs")
        if ".." in guide.parts or not (root.parent / guide).is_file():
            raise ValueError(f"Missing guide for {command}")
        wrapper = ident("_".join(words))
        if wrapper not in functions:
            raise ValueError(f"Missing Python wrapper for {command}")
        options = entry["options"]
        synopsis = ["sprezzatura", command]
        for key, spec in options.items():
            if spec["required"]:
                synopsis.append("--" + key)
                if spec["type"] != "flag":
                    synopsis.append("<" + spec["type"] + ">")
        if any(not s["required"] for s in options.values()):
            synopsis.append("[options]")
        if entry.get("subcommands"):
            synopsis.append("[prefix options] <action> <arguments>")
        number, decision = USE[command]
        lines = [
            f"# sprezzatura {command}",
            "",
            decision,
            "",
            f"[Step {number:02}](../../pipeline/{STAGES[number]}.md) · [Runtime variables](../environment.md)",
            "",
            f"[Procedure and constraints](../../{guide.as_posix()}) · [All commands](../commands.md) · [Result and recovery](../recovery.md)",
            "",
            "## Synopsis",
            "",
            "```text",
            " ".join(synopsis),
            "```",
            "",
            f"Python · [commands.{wrapper}](../modules/commands.md#{wrapper})",
            "",
        ]
        if "config" in options and "source" in options:
            lines += [
                (
                    "Supply `--config` or all five inline options "
                    "(`--source`, `--voxel-um`, `--frame`, `--sheet-step`, `--calibration`)."
                ),
                "",
            ]
            if command in {
                "mesh",
                "flatten",
                "render",
                "export-sheets",
                "prepared mesh",
                "prepared render",
                "prepared surfaces",
            }:
                lines += [
                    "For inline CT input, also supply `--level` for the surface.",
                    "",
                ]
        if command in {"logs", "report", "monitor"}:
            lines += ["Supply exactly one of `--output` or `--log`.", ""]
        if command == "worker":
            lines += [
                "Choose `--assignment` or `--queue`. Use `--once` only with `--queue`.",
                "",
            ]
        if entry["config"] is not None:
            lines += [f"Configuration reader · {literal(entry['config'])}", ""]
        if command in {"reconstruct", "benchmark", "scroll run"}:
            lines += [
                "Before you select options, examine the [catalogue limits and audit routes](../commands.md#coverage-limits).",
                "",
            ]
        lines += [
            "## Example invocation",
            "",
            "Use the linked procedure to prepare the inputs. Select a valid workspace. Replace example paths and values.",
            "",
            "```sh",
            example(command, options),
            "```",
            "",
            "Read the [exit rules](../../tutorials/native-workflow.md#interpret-process-results) for the applicable command family.",
            "Before you continue a paused job or accept a product, examine the result.",
            "",
        ]
        lines.extend(option_sections(command, entry))
        lines += ["", "## Queue routing", ""]
        if command in data["queue"]:
            routing = data["queue"][command]
            lines.append(
                "Listed for submission. Examine the [worker policy](../native-worker.md) and the active deployment."
            )
            for action, target in routing.items():
                lines += ["", f"{action.capitalize()} · {literal(target)}"]
            if exclusions := data["queue_excluded_options"].get(command):
                lines += ["", "Excluded options · " + literal(exclusions)]
        else:
            lines.append(
                "The queue catalogue omits this command as a submission target."
            )
        (root / file).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return index


def status(path: str) -> str:
    if path == "getting-started/delivery.md":
        return "Proposed"
    if path in {
        "migration/private-cpu.md",
        "migration/image.md",
        "tutorials/native-gpu.md",
    }:
        return "Experimental"
    if path.startswith(("archive/", "adr/")) or path in {
        "guides/field/native-precision.md",
        "guides/field/native-quant-bench.md",
        "guides/field/winding-input.md",
        "explanation/surface-extraction-flattening-performance.md",
        "migration/december-2026.md",
        "migration/PARIS4_REPORT.md",
        "migration/gpu-runner.md",
        "migration/slim.md",
        "migration/slim-direct.md",
        "migration/studio-loopback.md",
        "migration/studio-web-radix.md",
        "migration/studio.md",
        "migration/status-history.md",
        "spec-audit.md",
    }:
        return "Historical"
    return "Current"


def navigation(items: list[Any]) -> list[str]:
    paths = []
    for item in items:
        if isinstance(item, str):
            paths.append(item)
        else:
            for children in item.values():
                paths.extend(
                    navigation(children) if isinstance(children, list) else [children]
                )
    return paths


def check_navigation(nav: list[Any], sources: set[str]) -> list[str]:
    paths = navigation(nav)
    if sources != set(paths) or len(paths) != len(sources):
        raise ValueError(
            f"Navigation must list each source once. Missing {sorted(sources - set(paths))}, unknown {sorted(set(paths) - sources)} or duplicate entry"
        )
    return paths


def notebook_pages(docs: Path, repo: str) -> list[str]:
    """Publish the indexed sources without running cells or embedding outputs."""
    root = docs / "notebooks"
    guide = (root / "README.md").read_text()
    books = [
        ROOT / "docs/notebooks/patch.ipynb",
        ROOT / "docs/notebooks/real-ct.ipynb",
        *sorted((ROOT / "notebooks").glob("*/*.ipynb")),
        *sorted((ROOT / "python/sprezzatura/examples").glob("*.ipynb")),
    ]
    allowed = {
        root / book.name for book in books if book.parent == ROOT / "docs/notebooks"
    }
    if set(docs.rglob("*.ipynb")) != allowed:
        raise ValueError("Keep private notebook copies outside docs/")
    if len({book.stem for book in books}) != len(books):
        raise ValueError("Duplicate notebook name")
    links = {book: book.with_suffix(".md").name for book in books}

    def target(book: Path, match: re.Match[str]) -> str:
        href = match[1]
        if href.startswith(("https:", "http:", "#")):
            return match[0]
        path, _, fragment = href.partition("#")
        source = (book.parent / path).resolve()
        if source in links:
            dest = links[source]
        elif source.is_relative_to(ROOT / "docs"):
            dest = "../" + str(source.relative_to(ROOT / "docs"))
        else:
            dest = repo + str(source.relative_to(ROOT))
        return "](" + dest + ("#" + fragment if fragment else "") + ")"

    pages = []
    for book, page in links.items():
        source = str(book.relative_to(ROOT))
        local = book.parent == ROOT / "docs/notebooks"
        real = book.name == "real-ct.ipynb"
        colab = source.startswith("notebooks/")
        url = book.name if local else repo + source
        if f"]({url})" not in guide or book.is_symlink():
            raise ValueError(f"Unlisted notebook or link: {source}")
        content = book.read_bytes()
        if not local:
            (root / book.name).write_bytes(content)
        cells = json.loads(content)["cells"]
        if any("attachments" in cell for cell in cells):
            raise ValueError(f"Do not publish notebook attachments in {source}")
        title, _, intro = "".join(cells[0]["source"]).partition("\n")
        actions = [
            f'<a href="../{book.name}" download>Download .ipynb</a>',
            "[Run instructions](README.md#replay-a-real-crop)"
            if real
            else "[Run instructions](README.md)",
        ]
        if colab:
            actions.append(
                f"[Open in Colab]({repo.replace('https://github.com/', 'https://colab.research.google.com/github/')}{source})"
            )
        lines = [
            title,
            '<div class="start-links" markdown="1">\n',
            " ".join(actions),
            "\n</div>",
        ]
        if colab:
            lines.append(
                "For a test without Drive, set `SYNTHETIC_SMOKE=true` and `DRIVE_ROOT=/content/sprezzatura-runs` "
                "before you run the first cell. Use a [matching checkout](README.md#run-the-colab-workflows)."
            )
        if cells[0]["cell_type"] != "markdown" or not title.startswith("# "):
            raise ValueError(f"Missing notebook title in {source}")
        for i, cell in enumerate(cells):
            text = "".join(cell["source"]) if i else intro
            if cell["cell_type"] == "markdown":
                text = re.sub(r"^\[!\[Open In Colab\].*$", "", text, flags=re.MULTILINE)
                text = re.sub(
                    r"\]\(([^)]+)\)", lambda m, book=book: target(book, m), text
                )
                if local and i:
                    key = cell["id"]
                    heading, _, body = text.partition("\n")
                    text = (
                        f"{heading} {{#{key}}}\n\n"
                        f"[Stage guide](../pipeline/{key}.md#how-it-works)\n\n{body}\n\n"
                    )
                    if real:
                        text += f'<div data-ct-stage="{key}"></div>'
                    else:
                        text += f"![{heading.removeprefix('## ')}](../assets/pipeline/{key}.svg)"
                lines.append(text.strip())
            elif (
                cell["cell_type"] == "code"
                and not cell["outputs"]
                and cell["execution_count"] is None
            ):
                language = "bash" if colab else "python"
                block = f"```{language}\n{text.rstrip()}\n```"
                if colab:
                    block = (
                        f'??? example "Show Bash cell · {cell["id"]}"\n\n'
                        + textwrap.indent(block, "    ")
                    )
                lines.append(block)
            else:
                raise ValueError(f"Unexpected cell or saved output in {source}")
        (root / page).write_text("\n\n".join(lines) + "\n")
        pages.append("notebooks/" + page)
    # Source Markdown still opens the notebooks in the checkout. In the site,
    # link to the corresponding local preview, including the specific exercise.
    for path in [
        root / "README.md",
        *(docs / "pipeline").glob("*.md"),
        docs / "developers/models.md",
        docs / "ref/sdk.md",
    ]:
        text = path.read_text()
        for book, page in links.items():
            dest = page if path.parent == root else "../notebooks/" + page
            if book.parent == ROOT / "docs/notebooks":
                url = book.name if path.parent == root else "../notebooks/" + book.name
                if path.parent == docs / "pipeline" and path.name != "README.md":
                    dest += "#" + path.stem
            else:
                url = repo + str(book.relative_to(ROOT))
            text = text.replace(f"]({url})", f"]({dest})")
        path.write_text(text)
    return pages


def build(stage: Path, revision: str) -> None:
    import yaml

    docs = stage / "docs"
    if (
        not re.fullmatch("[0-9a-f]{40}", revision)
        or docs.resolve() == ROOT / "docs"
        or not (docs / "migration/status-history.md").is_file()
    ):
        raise ValueError("Expected a preprocessed temporary site and checkout revision")
    config = stage / "navigation.yml"
    settings = yaml.safe_load(config.read_text())
    nav = settings["nav"]
    references = next(section["Reference"] for section in nav if "Reference" in section)
    repo = f"https://github.com/LimeGS/sprezzatura/blob/{revision}/"
    pipeline = next(section["Pipeline"] for section in nav if "Pipeline" in section)
    books = next(
        item["Notebooks"]
        for item in pipeline
        if isinstance(item, dict) and "Notebooks" in item
    )
    books.extend(notebook_pages(docs, repo))
    root = docs / "ref"
    for group, index, pages in [
        ("CLI", "commands.md", command_pages(root, json.loads(CATALOGUE.read_text()))),
        ("Python", "python.md", python_pages(root, repo)),
    ]:
        items = next(
            section[group]
            for section in references
            if isinstance(section, dict) and group in section
        )
        if group == "CLI":
            for number, slug in STAGES.items():
                with (docs / "pipeline" / (slug + ".md")).open(
                    "a", encoding="utf-8"
                ) as guide:
                    guide.write(stage_links(number, pages))
            with (root / "recipe.md").open("a", encoding="utf-8") as recipe:
                recipe.write(recipe_tables())
        with (root / index).open("a", encoding="utf-8") as stream:
            if group == "CLI":
                stream.write(command_index(pages))
            else:
                stream.write(f"\n## {group} index\n\n")
            for title, path in pages.items():
                if group != "CLI":
                    stream.write(f"- [`{title}`]({path})\n")
                items.append({title: "ref/" + path})
    sources = {p.relative_to(docs).as_posix() for p in docs.rglob("*.md")}
    paths = check_navigation(nav, sources)
    for name in paths:
        page = docs / name
        body = page.read_text(encoding="utf-8")
        label = status(name)
        if name.startswith("ref/modules/"):
            body = body.replace("<pre>", '<pre class="sdk-doc">')
        meta = f'<div class="page-state" data-state="{label}">{label} · Research candidate · {revision[:7]}</div>'
        if name == "api.md":
            meta += '\n\n<a href="../reference/index.html">Open the engine API in this build</a>'
        body = re.sub(
            r"^# .+$",
            lambda m, meta=meta: m[0] + "\n\n" + meta,
            body,
            count=1,
            flags=re.MULTILINE,
        )
        page.write_text(body, encoding="utf-8")
    config.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    (stage / "navigation.json").write_text(json.dumps(nav), encoding="utf-8")
    print(f"Portal includes {len(paths)} pages at {revision[:7]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("revision")
    args = parser.parse_args()
    build(args.stage, args.revision)
