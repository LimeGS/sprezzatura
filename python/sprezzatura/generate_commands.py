"""Generate python/sprezzatura/src/sprezzatura/commands.py from apps/native/catalogue.json.

Usage: python3 python/sprezzatura/generate_commands.py [--check]
--check exits 1 when the committed module differs from the catalogue.
"""

from __future__ import annotations

import hashlib
import json
import keyword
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
        "from .workflow import Result",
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
            continue
        required, optional = [], []
        for option, spec in entry["options"].items():
            kind = TYPES[spec["type"]]
            if option == "config":
                kind = f"{kind} | Mapping[str, Any]"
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
                optional.append(f"{param}: {kind} | None = None")
        params = ["*", *required, *optional, "check: bool = True"]
        if "config" in entry["options"]:
            params.append("config_dir: str | os.PathLike[str] | None = None")
        lines += ["", f"def {name}("]
        lines += [f"    {p}," for p in params]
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


def main() -> int:
    text = render()
    catalogue = json.loads(CATALOGUE.read_text())
    queue = catalogue["queue"]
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
        "Operation = Literal[",
        *(f"    {json.dumps(name)}," for name in queue),
        "]",
        "ROUTES = {",
    ]
    for name, record in metadata.items():
        lines.append(f"    {json.dumps(name)}: {{")
        for key, value in record.items():
            if isinstance(value, list) and value:
                lines.append(f"        {json.dumps(key)}: [")
                lines.extend(f"            {json.dumps(item)}," for item in value)
                lines.append("        ],")
            else:
                lines.append(f"        {json.dumps(key)}: {json.dumps(value)},")
        lines.append("    },")
    generated = "\n".join([*lines, "}", ""])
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
