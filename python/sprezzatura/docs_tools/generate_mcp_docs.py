"""Generate the MCP tool tables in docs/ref/native-mcp.md from apps/native/mcp.cpp.

Usage: python3 python/sprezzatura/docs_tools/generate_mcp_docs.py [--check]
--check exits 1 when docs/ref/native-mcp.md differs from the generated tables.
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MCP_SOURCE = ROOT / "apps/native/mcp.cpp"
CATALOGUE = ROOT / "apps/native/catalogue.json"
DOC_PATH = ROOT / "docs/ref/native-mcp.md"

BEGIN_MARKER = "<!-- BEGIN GENERATED MCP TOOLS -->"
END_MARKER = "<!-- END GENERATED MCP TOOLS -->"

FAMILY_HEADINGS = {
    "Original 6 core tools (preserved names & schemas)": "Core workflow tools",
    "Diagnostics, host inspection & observability": "Diagnostics, host inspection and observability",
    "Scroll, prepared, sheets, reconstruct & benchmark workflows": "Scroll, prepared, sheets, reconstruct and benchmark workflows",
    "Standalone mesh / pyramid / field utilities": "Standalone mesh, pyramid and field utilities",
    "Geometry operations": "Geometry operations",
    "Local scientific config-driven operations": "Local scientific config-driven operations",
}


@dataclass(frozen=True)
class ToolSchema:
    required: tuple[str, ...]
    optional: tuple[str, ...]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    cli_name: str
    description: str
    kind: str
    family: str


def parse_schemas(cpp_text: str) -> dict[str, ToolSchema]:
    """Extract required and optional argument names per ToolKind from Tool::schema()."""
    match = re.search(
        r"std::string\s+schema\(\)\s+const\s*\{.*?switch\s*\(kind\)\s*\{(.*?)\n\s*\}\s*\n\s*return\s+R\"\(",
        cpp_text,
        re.DOTALL,
    )
    if not match:
        raise ValueError("Could not locate Tool::schema() switch block in mcp.cpp")
    body = match.group(1)

    schemas: dict[str, ToolSchema] = {}
    pending_kinds: list[str] = []
    required: list[str] = []
    optional: list[str] = []

    case_re = re.compile(r"^\s*case\s+ToolKind::(\w+)\s*:\s*$")
    add_re = re.compile(r'^\s*add\(\s*"([^"]+)"\s*,\s*(true|false)\b')
    break_re = re.compile(r"^\s*break;\s*$")

    for line in body.splitlines():
        if m := case_re.match(line):
            pending_kinds.append(m.group(1))
        elif m := add_re.match(line):
            arg_name = m.group(1)
            is_required = m.group(2) == "true"
            if is_required:
                required.append(arg_name)
            else:
                optional.append(arg_name)
        elif break_re.match(line):
            if not pending_kinds:
                raise ValueError(
                    "Found break without preceding ToolKind case in schema()"
                )
            schema = ToolSchema(tuple(required), tuple(optional))
            for kind in pending_kinds:
                if kind in schemas:
                    raise ValueError(f"Duplicate ToolKind in schema(): {kind}")
                schemas[kind] = schema
            pending_kinds.clear()
            required.clear()
            optional.clear()

    if pending_kinds:
        schema = ToolSchema(tuple(required), tuple(optional))
        for kind in pending_kinds:
            schemas[kind] = schema

    if not schemas:
        raise ValueError("No ToolKind schemas parsed from apps/native/mcp.cpp")
    return schemas


def parse_tools(cpp_text: str) -> list[ToolSpec]:
    """Extract ordered MCP tool definitions and family headers from available_tools()."""
    match = re.search(
        r"const\s+std::vector<Tool>&\s+available_tools\(\)\s*\{.*?static\s+const\s+std::vector<Tool>\s+items\{(.*?)\n\s*\};",
        cpp_text,
        re.DOTALL,
    )
    if not match:
        raise ValueError("Could not locate available_tools() in mcp.cpp")
    body = match.group(1)

    comment_re = re.compile(r"^\s*//\s*(.+?)\s*$")
    tool_re = re.compile(
        r'^\s*\{\s*"((?:\\.|[^"\\])*)"\s*,\s*"((?:\\.|[^"\\])*)"\s*,\s*"((?:\\.|[^"\\])*)"\s*,\s*ToolKind::(\w+)\s*\}\s*,?\s*$'
    )

    tools: list[ToolSpec] = []
    seen_names: set[str] = set()
    current_family: str | None = None

    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if m := comment_re.match(line):
            comment = m.group(1)
            current_family = FAMILY_HEADINGS.get(comment, comment)
            continue
        if m := tool_re.match(line):
            if current_family is None:
                raise ValueError(f"Tool defined before any family comment: {line}")
            name = json.loads(f'"{m.group(1)}"')
            cli_name = json.loads(f'"{m.group(2)}"')
            description = json.loads(f'"{m.group(3)}"')
            kind = m.group(4)
            if name in seen_names:
                raise ValueError(f"Duplicate MCP tool name: {name}")
            seen_names.add(name)
            tools.append(ToolSpec(name, cli_name, description, kind, current_family))
            continue
        raise ValueError(f"Unrecognized line in available_tools(): {line}")

    if not tools:
        raise ValueError("No tools parsed from available_tools() in mcp.cpp")
    return tools


def load_catalogue_guides(catalogue_path: Path = CATALOGUE) -> dict[str, str]:
    """Map CLI command names to guide paths relative to the repository root."""
    doc = json.loads(catalogue_path.read_text(encoding="utf-8"))
    guides: dict[str, str] = {}
    for entry in doc["commands"]:
        cli_name = " ".join(entry["command"])
        guide = entry["guide"]
        if not (ROOT / guide).is_file():
            raise ValueError(f"Missing guide {guide} for CLI command {cli_name}")
        guides[cli_name] = guide
    return guides


def format_args(args: tuple[str, ...]) -> str:
    if not args:
        return "None"
    return ", ".join(f"`{arg}`" for arg in args)


def render_tools_section(
    mcp_source: Path = MCP_SOURCE,
    catalogue_path: Path = CATALOGUE,
    link_base: Path = DOC_PATH.parent,
) -> str:
    """Render the Markdown section for all MCP tools grouped by family."""
    cpp_text = mcp_source.read_text(encoding="utf-8")
    schemas = parse_schemas(cpp_text)
    tools = parse_tools(cpp_text)
    guides = load_catalogue_guides(catalogue_path)

    families: list[tuple[str, list[ToolSpec]]] = []
    family_map: dict[str, list[ToolSpec]] = {}
    for tool in tools:
        if tool.kind not in schemas:
            raise ValueError(f"Missing schema for ToolKind::{tool.kind} ({tool.name})")
        if tool.cli_name not in guides:
            raise ValueError(
                f"MCP tool '{tool.name}' references CLI command '{tool.cli_name}' missing from apps/native/catalogue.json"
            )
        if tool.family not in family_map:
            bucket: list[ToolSpec] = []
            family_map[tool.family] = bucket
            families.append((tool.family, bucket))
        family_map[tool.family].append(tool)

    lines: list[str] = [
        BEGIN_MARKER,
        f"The native stdio server exposes {len(tools)} local CPU tools across {len(families)} families.",
        "Regenerate these tables with `python3 python/sprezzatura/docs_tools/generate_mcp_docs.py` after a change to `apps/native/mcp.cpp` or `apps/native/catalogue.json`.",
        "",
    ]

    for family_name, family_tools in families:
        lines.append(f"### {family_name} ({len(family_tools)})")
        lines.append("")
        lines.append(
            "| Tool | CLI command | Required arguments | Optional arguments | Purpose |"
        )
        lines.append("| --- | --- | --- | --- | --- |")
        for tool in family_tools:
            schema = schemas[tool.kind]
            guide_rel = os.path.relpath(
                ROOT / guides[tool.cli_name], link_base
            ).replace(os.sep, "/")
            cli_link = f"[`{tool.cli_name}`]({guide_rel})"
            purpose = tool.description.replace("|", "\\|")
            lines.append(
                f"| `{tool.name}` | {cli_link} | {format_args(schema.required)} | {format_args(schema.optional)} | {purpose} |"
            )
        lines.append("")

    lines.append(END_MARKER)
    return "\n".join(lines)


def update_document(
    doc_text: str,
    generated_section: str,
) -> str:
    """Replace the generated section between explicit markers in doc_text."""
    begin_count = doc_text.count(BEGIN_MARKER)
    end_count = doc_text.count(END_MARKER)
    if begin_count != 1 or end_count != 1:
        raise ValueError(
            f"Expected exactly one {BEGIN_MARKER} and one {END_MARKER} marker in docs/ref/native-mcp.md"
        )
    start = doc_text.index(BEGIN_MARKER)
    end = doc_text.index(END_MARKER)
    if end < start:
        raise ValueError(
            "Generated MCP tool markers are out of order in docs/ref/native-mcp.md"
        )
    return doc_text[:start] + generated_section + doc_text[end + len(END_MARKER) :]


def main(argv: list[str] | None = None, doc_path: Path = DOC_PATH) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args not in ([], ["--check"]):
        raise SystemExit("expected [--check]")
    generated_section = render_tools_section()
    current = doc_path.read_text(encoding="utf-8")
    updated = update_document(current, generated_section)
    if args == ["--check"]:
        if current != updated:
            display = (
                doc_path.relative_to(ROOT)
                if doc_path.is_relative_to(ROOT)
                else doc_path
            )
            print(
                f"{display} is stale; run python3 python/sprezzatura/docs_tools/generate_mcp_docs.py"
            )
            return 1
        return 0
    doc_path.write_text(updated, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
