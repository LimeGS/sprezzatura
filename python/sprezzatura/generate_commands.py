"""Generate python/sprezzatura/src/sprezzatura/commands.py from apps/native/catalogue.json.

Usage: python3 python/sprezzatura/generate_commands.py [--check]
--check exits 1 when the committed module differs from the catalogue.
"""

from __future__ import annotations

import hashlib
import json
import keyword
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOGUE = ROOT / "apps/native/catalogue.json"
MODULE = ROOT / "python/sprezzatura/src/sprezzatura/commands.py"
TYPES = {
    "path": "str | os.PathLike[str]",
    "string": "str",
    "integer": "int",
    "number": "float",
    "flag": "bool",
}
RESERVED = set(keyword.kwlist)


def ident(text: str) -> str:
    name = text.replace("-", "_")
    return name + "_" if name in RESERVED else name


def render() -> str:
    doc = json.loads(CATALOGUE.read_text())
    lines = [
        '"""Typed wrappers of every native workflow command. Generated; do not edit.',
        "",
        "Regenerate with `python3 python/sprezzatura/generate_commands.py` after a change to",
        "apps/native/catalogue.json. Each function runs the command in process through",
        ":func:`sprezzatura.workflow.run`; see that module for configuration mappings,",
        "cancellation and exit codes.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "import os",
        "from collections.abc import Mapping",
        "from typing import Any, Literal",
        "",
        "from .workflow import Result, _wfrows",
        "from .workflow import run as _run",
        "",
    ]
    names = []
    for entry in doc["commands"]:
        words = entry["command"]
        name = ident("_".join(words))
        names.append(name)
        if name == "wfrows":
            lines += [
                "",
                "def wfrows(*words: str, check: bool = True) -> Result:",
                f'    """`sprezzatura wfrows`: {entry["summary"]}',
                f"    Guide: {entry['guide']}.",
                '    """',
                '    return _run(["wfrows", *words], check=check)',
                "",
            ]
            for action, args in entry["subcommands"].items():
                name = "wfrows_" + ident(action)
                names.append(name)
                advance = "iterations" in args or "target" in args
                lines += ["", f"def {name}("]
                for arg in args:
                    kind = "str | os.PathLike[str]"
                    if arg in ("iterations", "target"):
                        kind = "int"
                    elif arg == "generation":
                        kind = "str"
                    lines.append(f"    {arg}: {kind},")
                lines.append("    *,")
                options = []
                for key, kind in entry["prefix_options"].items():
                    if key == "events" and not advance:
                        continue
                    param = ident(key)
                    options.append(param)
                    annotation = (
                        "bool = False" if kind == "flag" else "int | None = None"
                    )
                    if action == "schedule" and key == "block-size":
                        annotation = "int"
                    lines.append(f"    {param}: {annotation},")
                lines += ["    check: bool = True,", ") -> Result:"]
                lines.append(f'    """Run `wfrows {action}`. See {entry["guide"]}."""')
                lines += ["    return _wfrows(", f'        "{action}",']
                lines.extend(f"        {arg}," for arg in args)
                lines.extend(f"        {key}={key}," for key in options)
                lines += ["        check=check,", "    )", ""]
            continue
        required, optional = [], []
        for option, spec in entry["options"].items():
            kind = TYPES[spec["type"]]
            if option == "config":
                kind = f"{kind} | Mapping[str, Any]"
            if name == "remote_call" and option == "arguments":
                kind = "str | Mapping[str, Any]"
            if option == "device":
                kind = f"{kind} | list[str]"
            if "enum" in spec:
                kind = "Literal[" + ", ".join(json.dumps(v) for v in spec["enum"]) + "]"
            param = ident(option)
            if spec["required"]:
                required.append(f"{param}: {kind}")
            elif spec["type"] == "flag":
                optional.append(f"{param}: bool = False")
            else:
                line = f"{param}: {kind} | None = None"
                if "enum" in spec and len(f"    {line},") > 88:
                    vals = ", ".join(json.dumps(v) for v in spec["enum"])
                    if len(f"    {param}: {kind}") > 88:
                        optional.append(
                            f"{param}: Literal[\n        {vals}\n    ]\n    | None = None"
                        )
                    else:
                        optional.append(f"{param}: {kind}\n    | None = None")
                else:
                    optional.append(line)
        params = ["*", *required, *optional, "check: bool = True"]
        if "config" in entry["options"]:
            params.append("config_dir: str | os.PathLike[str] | None = None")
        lines += ["", f"def {name}("]
        for p in params:
            line = f"    {p},"
            if len(line) > 88 and " | None = None" in p:
                head, tail = p.split(" | None = None", 1)
                if (
                    len(f"    {head}") > 88
                    and "Literal[" in head
                    and head.endswith("]")
                ):
                    prefix, inner = head.split("Literal[", 1)
                    lines.extend(
                        [
                            f"    {prefix}Literal[",
                            f"        {inner[:-1]}",
                            "    ]",
                            f"    | None = None{tail},",
                        ]
                    )
                else:
                    lines.extend([f"    {head}", f"    | None = None{tail},"])
            else:
                lines.append(line)
        lines.append(") -> Result:")
        doc_lines = [f"`sprezzatura {' '.join(words)}`: {entry['summary']}"]
        if entry.get("config"):
            doc_lines.append(f"Configuration: {entry['config']}.")
        doc_lines.append(f"Guide: {entry['guide']}.")
        if entry["options"]:
            doc_lines.append("")
            for option, spec in entry["options"].items():
                default = f" Default {spec['default']}." if "default" in spec else ""
                need = " Required." if spec["required"] else ""
                doc_lines.append(
                    f"{ident(option)}: --{option}. {spec['description']}{need}{default}"
                )
        lines.append('    """' + doc_lines[0])
        lines += [f"    {line}" if line else "" for line in doc_lines[1:]]
        lines.append('    """')
        call = [f"{ident(o)}={ident(o)}" for o in entry["options"]]
        call.append("check=check")
        if "config" in entry["options"]:
            call.append("config_dir=config_dir")
        lines.extend(["    return _run(", f"        {json.dumps(' '.join(words))},"])
        lines.extend(f"        {arg}," for arg in call)
        lines.append("    )")
        lines.append("")
    lines += ["", "__all__ = ["] + [f'    "{n}",' for n in sorted(names)] + ["]", ""]
    text = "\n".join(lines)
    while "\n\n\n\n" in text:
        text = text.replace("\n\n\n\n", "\n\n\n")
    return text


def studio_bindings(source: Path, destination: Path) -> None:
    """Generate deployment-specific clients from an authenticated remote list."""
    tools = json.loads(source.read_bytes())["tools"]
    if not isinstance(tools, list) or not tools:
        raise ValueError("expected Studio tools")
    c = ["#pragma once", "#include <sprezzatura/sprezzatura.h>"]
    cpp = [
        "#pragma once",
        "#include <sprezzatura/sdk.hpp>",
        "namespace sprezzatura::studio {",
    ]
    py = [
        "from typing import Any, NotRequired, TypedDict",
        "from sprezzatura.commands import remote_call as _call",
        "from sprezzatura.workflow import Result",
    ]
    seen = set()
    for tool in tools:
        original = tool["name"]
        if not re.fullmatch("[A-Za-z0-9_-]{1,64}", original) or original in seen:
            raise ValueError("invalid or duplicate Studio tool name")
        seen.add(original)
        # Reserve the escape prefix and keep C/C++ function and type names disjoint.
        name = original
        if (
            not re.fullmatch("[a-z][a-z0-9_]*", name)
            or "__" in name
            or name.startswith("encoded_")
            or name.endswith(("_", "_args"))
        ):
            name = "encoded_" + original.encode("ascii").hex()
        schema = tool["inputSchema"]
        fields = schema["properties"]
        if set(fields) - {"path", "query", "headers", "body", "body_base64"}:
            raise ValueError("unknown Studio argument group")
        c.extend(
            [
                f"typedef struct {{ const char *json; const char *correlation; }} sz_{name}_args;",
                f"static inline int sz_studio_{name}(sz_{name}_args args, char **out, char **err) {{",
                f'    const char *words[] = {{"remote", "call", "--tool", "{original}", "--arguments",',
                '                           args.json, "--correlation", args.correlation};',
                "    return sz_run_v1(words, args.correlation && *args.correlation ? 8 : 6, out, err);",
                "}",
            ]
        )
        cpp.extend(
            [
                f"struct {name}_args {{ std::string json; std::string correlation; }};",
                f"[[nodiscard]] inline Result call_{name}(const {name}_args& args) {{",
                f'    return sprezzatura::remote_call("{original}", args.json, args.correlation);',
                "}",
            ]
        )
        py.extend(["", "", f"class Args_{name}(TypedDict):"])
        for field in sorted(fields):
            kind = "str" if field == "body_base64" else "dict[str, Any]"
            if field == "body" and fields[field].get("type") != "object":
                kind = "Any"
            if field not in schema.get("required", []):
                kind = f"NotRequired[{kind}]"
            py.append(f"    {field}: {kind}")
        if not fields:
            py.append("    pass")
        py.extend(
            [
                "",
                "",
                f"def call_{name}(arguments: Args_{name}, *, correlation: str | None = None,",
                "              check: bool = True) -> Result:",
                f'    return _call(tool="{original}", arguments=arguments, correlation=correlation, check=check)',
            ]
        )
    cpp.append("}")
    destination.mkdir()
    for suffix, lines in (("h", c), ("hpp", cpp), ("py", py)):
        (destination / f"studio_client.{suffix}").write_text("\n".join([*lines, ""]))


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "--studio":
        studio_bindings(Path(sys.argv[2]), Path(sys.argv[3]))
        return 0
    if sys.argv[1:] not in ([], ["--check"]):
        raise SystemExit("expected [--check] or --studio TOOLS.json NEW_DIRECTORY")
    text = render()
    catalogue = json.loads(CATALOGUE.read_text())
    queue = catalogue["queue"]
    project_files = catalogue["project_files"]
    if any(queue[name] for name in project_files):
        raise ValueError("A project file operation must be terminal")
    routes = set(queue).union(*(row.values() for row in queue.values()))
    commands = {" ".join(c["command"]): c for c in catalogue["commands"]}
    metadata = {
        name: {
            **queue.get(name, {}),
            "summary": commands[name]["summary"],
            "options": sorted(
                commands[name]["options"].keys()
                - set(catalogue["queue_excluded_options"].get(name, []))
            ),
        }
        for name in sorted(routes)
    }
    target = MODULE.with_name("_queue_catalogue.py")
    lines = [
        "# Generated by python/sprezzatura/generate_commands.py. Do not edit.",
        "from typing import Literal",
        "",
        f'CATALOGUE_SHA256 = "{hashlib.sha256(CATALOGUE.read_bytes()).hexdigest()}"',
        "INLINE_TYPES = {",
        *(
            f'    "{key}": "{value["type"]}",'
            for key, value in commands["plan"]["options"].items()
            if key != "config"
        ),
        "}",
        "Operation = Literal[",
        *(f"    {json.dumps(name)}," for name in queue),
        "]",
    ]
    for variable, records in (("PROJECT_FILES", project_files), ("ROUTES", metadata)):
        lines.append(f"{variable} = {{")
        for name, record in records.items():
            lines.append(f"    {json.dumps(name)}: {{")
            for key, value in record.items():
                if isinstance(value, list) and value:
                    lines.append(f"        {json.dumps(key)}: [")
                    lines.extend(f"            {json.dumps(item)}," for item in value)
                    lines.append("        ],")
                else:
                    lines.append(f"        {json.dumps(key)}: {json.dumps(value)},")
            lines.append("    },")
        lines.append("}")
    generated = "\n".join([*lines, ""])
    if sys.argv[1:] == ["--check"]:
        if MODULE.read_text() != text or target.read_text() != generated:
            print(
                f"{MODULE.relative_to(ROOT)} is stale; run python/sprezzatura/generate_commands.py"
            )
            return 1
        return 0
    MODULE.write_text(text)
    target.write_text(generated)
    return 0


if __name__ == "__main__":
    sys.exit(main())
