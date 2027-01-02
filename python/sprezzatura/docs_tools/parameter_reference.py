"""Compose the command-specific operator tables from reviewed native reader data."""

from __future__ import annotations

import html
from collections.abc import Mapping
from typing import Any

from auxiliary_options import AUXILIARY
from chart_options import CHART
from command_options import ACTIONS, PREFIX, PREPARED, Row, resolve
from command_use import STAGES, USE
from geometry_options import GEOMETRY
from recipe_options import INLINE, RECIPE
from reconstruction_options import RECONSTRUCTION
from spiral_options import SPIRAL
from stream_options import STREAM, WINDING_PLAN
from surface_options import SURFACE
from volume_options import VOLUME

Fields = Mapping[str, Row]
CONFIGS: dict[str, Fields] = {
    **AUXILIARY,
    **CHART,
    **GEOMETRY,
    **SPIRAL,
    **STREAM,
    **SURFACE,
    **VOLUME,
}
CONFIGS["scroll verify"] = CONFIGS["scroll solve"]

PIN = "64 lowercase SHA-256 hex digits"
WORKER: Fields = {
    "schema": (
        "`sprezzatura-attempt-v1`",
        "Required",
        "Use the direct assignment format. Queue requests have a separate envelope.",
    ),
    "attempt_id": (
        "1–128 ASCII letters, digits, dots, hyphens or underscores",
        "Required",
        "Give each execution a separate identifier. Examine the extra queue naming rules.",
    ),
    "workspace": (
        "Existing directory",
        "Required",
        "Resolve the job workspace under the worker root.",
    ),
    "output_path": (
        "Direct child of workspace",
        "Required",
        "Match the destination selected by --output.",
    ),
    "argv": (
        "4–64 nonempty strings of up to 8192 bytes each",
        "Required",
        "Separate command words, flags and values. Exclude CR, LF and NUL. Follow the worker allowlist.",
    ),
    "binary_sha256": (PIN, "Required", "Pin the executing binary."),
    "config_sha256": (
        PIN,
        "Only and always with --config",
        "Pin the configuration bytes before dispatch.",
    ),
    "source_sha256": (
        PIN,
        "Only and always for scroll run",
        "Pin the inner volume source recipe.",
    ),
    "manifest_sha256": (
        PIN,
        "Required for existing output",
        "Pin the previous manifest before continuation.",
    ),
    "env": (
        "Empty object",
        "Omitted",
        "The worker rejects environment overrides. Configure the supervisor instead.",
    ),
    "workspace_only": (
        "Boolean",
        "false",
        "Confine access to the workspace. Required for project operations, private queue inference, fetch and CUDA authorization.",
    ),
    "cuda_sha256": (
        PIN,
        "Conditional",
        "Only for isolated run, verify or resume. Match the deployment pin for the CUDA field library.",
    ),
    "provider_sha256": (
        PIN,
        "Queued inference",
        "Match the executable authorized by the supervisor.",
    ),
    "checkpoint_sha256": (
        PIN,
        "Queued inference",
        "Select an approved checkpoint for the requested model.",
    ),
    "precision_profile_sha256": (
        PIN,
        "Only with an inference profile",
        "Pin the precision profile bytes.",
    ),
}


def table(fields: Fields, prefix: str = "") -> str:
    lines = [
        "| Parameter | Values and units | Default or condition | Selection and effect |",
        "| --- | --- | --- | --- |",
    ]
    for key, row in fields.items():
        if len(row) != 3 or any(not value.strip() or "\n" in value for value in row):
            raise ValueError("Incomplete parameter " + key)
        cells = " | ".join(
            html.escape(text, quote=False).replace("|", "&#124;") for text in row
        )
        lines.append(f"| <code>{prefix}{html.escape(key)}</code> | {cells} |")
    return "\n".join(lines)


def recipe_tables() -> str:
    # Group related input descriptors, including members of array elements.
    groups: dict[str, dict[str, Row]] = {}
    for key, row in RECIPE.items():
        parent = key.split(".", 1)[0].removesuffix("[]")
        group = (
            parent
            if any(k.startswith((parent + ".", parent + "[]")) for k in RECIPE)
            else "General settings"
        )
        groups.setdefault(group, {})[key] = row
    return (
        "".join(f"\n\n## {group}\n\n{table(rows)}" for group, rows in groups.items())
        + "\n"
    )


def validate_names(data: dict[str, Any]) -> None:
    rows = data["commands"]
    names = {" ".join(row["command"]) for row in rows}
    if len(names) != len(rows) or names != USE.keys():
        raise ValueError(f"Invalid command coverage: {names ^ USE.keys()}")
    native = {
        "plan",
        "run",
        "prepare",
        "field",
        "mesh",
        "flatten",
        "render",
        "export-sheets",
        "infer",
        "infer-tiles",
        "scroll merge",
        *PREPARED,
    }
    actual = {
        " ".join(row["command"])
        for row in rows
        if "config" in row["options"] and row["config"] == "sprezzatura-native-v1"
    }
    if native != actual:
        raise ValueError(f"Unexpected native recipe readers: {native ^ actual}")
    configs = {
        " ".join(row["command"])
        for row in rows
        if "config" in row["options"] and row["config"] != "sprezzatura-native-v1"
    }
    if configs - {"worker"} != (CONFIGS.keys() - {"infer", "infer-tiles"}) | {
        "multi-turn"
    }:
        raise ValueError(f"Missing configuration reader: {configs ^ CONFIGS.keys()}")
    for entry in rows:
        command = " ".join(entry["command"])
        opts = entry["options"].keys()
        if command in RECONSTRUCTION and not RECONSTRUCTION[command].keys() <= opts | {
            "surface-cuda",
            "surface-precision",
        }:
            raise ValueError(f"Missing reconstruction controls on {command}")
        inline_extra = {
            "cudss",
            "extractor",
            "local-maxiter",
            "local-rtol",
            "robust-delta",
            "sheet-lock",
            "slab-cells",
            "spill-rows",
            "surface-cuda",
            "surface-precision",
            "tiff-compression-level",
        }
        expected_inline = (
            INLINE.keys() - inline_extra if command in PREPARED else INLINE.keys()
        )
        if (
            "config" in opts
            and "source" in opts
            and opts - {"config", "output", "iterations", "until"} != expected_inline
        ):
            raise ValueError(f"Unexpected inline controls on {command}")
        if command == "wfrows" and (
            entry["subcommands"].keys() != ACTIONS.keys()
            or entry["prefix_options"].keys() != PREFIX.keys()
        ):
            raise ValueError("Unexpected row solver interface")


def option_sections(command: str, entry: dict[str, Any]) -> list[str]:
    options = entry["options"]
    inline = "config" in options and "source" in options
    lines: list[str] = []
    if options:
        fields = {
            name: resolve(command, name, inline, options[name]) for name in options
        }
        lines.extend(["## Options", "", table(fields, "--"), ""])
    extra: dict[str, Row] = {}
    if command in RECONSTRUCTION:
        extra.update(
            {
                name: row
                for name, row in RECONSTRUCTION[command].items()
                if name not in options
            }
        )
    if command in PREPARED:
        extra["engine"] = resolve(command, "engine", False)
    if "iterations" in options:
        extra["native-iterations"] = (
            "Same as `--iterations`",
            "Alias",
            "Prefer `--iterations`. The parser rejects both spellings together.",
        )
    if extra:
        lines.extend(
            [
                "## Additional parser options",
                "",
                "These spellings are absent from the catalogue option list. First confirm support in the wrapper or worker.",
                "",
                table(extra, "--"),
                "",
            ]
        )
    if command == "wfrows":
        lines.extend(
            [
                "## Prefix options",
                "",
                "Place these controls before the action. A switch takes no argument.",
                "",
                table(PREFIX, "--"),
                "",
                "## Actions and ordered arguments",
                "",
                "Use a WFROWS1 file for input. Retain the same problem and solver settings for continuation.",
                "A directory identifies the session. For restart, specify the source session, generation SHA-256 and a new directory outside the source. Copy all 64 lowercase hex digits from a trusted snapshot or event.",
                "",
                "| Action and arguments | Selection and effect |",
                "| --- | --- |",
            ]
        )
        for action, params in entry["subcommands"].items():
            lines.append(f"| `{action} {' '.join(params)}` | {ACTIONS[action]} |")
        lines.extend(
            [
                "",
                "## Budgets",
                "",
                "Use 0–1000000 iterations for PCG or sweeps for Schwarz. The total cannot exceed 1000000.",
                "Use an additional budget with `resume` and an absolute target with `resume-to`.",
                "",
            ]
        )
    if entry["config"] == "sprezzatura-native-v1":
        lines.extend(
            [
                "## Native recipe",
                "",
                "See the [native recipe field dictionary](../recipe.md) for nested keys, defaults and route restrictions.",
                "",
            ]
        )
    if command in GEOMETRY and command not in {
        "orient-grid",
        "classify-predicates",
        "assemble-patches",
    }:
        lines += [
            "Use relative paths below the recipe directory. Omit links, empty components, `.` and `..`.",
            "Keep the output outside the inputs. See the [path rules](../native-orientation.md#command-recipes).",
            "",
        ]
    if command in CONFIGS:
        lines.extend(
            [
                "## Configuration fields",
                "",
                "Dots identify nested objects. Brackets identify array elements. Apply child requirements only inside the selected parent.",
                "",
                table(CONFIGS[command]),
                "",
            ]
        )
    if command == "winding":
        lines.extend(
            [
                "## Window plan",
                "",
                "Use the separate file `winding-surface/PLAN.json` inside the plan directory.",
                "",
                table(WINDING_PLAN),
                "",
            ]
        )
    if command == "multi-turn":
        lines.extend(
            [
                "## Multi-turn configuration",
                "",
                "See the [multi-turn recipe and constraints](../../guides/surfaces/native-sheet-extract.md).",
                "",
            ]
        )
    if command == "worker":
        lines.extend(
            [
                "## Assignment fields",
                "",
                "Use the worker policy for the permitted argument combinations. Its parser differs from the standalone command line.",
                "",
                table(WORKER),
                "",
            ]
        )
    return lines


def stage_links(stage: int, paths: dict[str, str]) -> str:
    lines = [
        "",
        "## Related commands",
        "",
        "| Command | When to use it |",
        "| --- | --- |",
    ]
    for name, (number, advice) in USE.items():
        if number == stage:
            lines.append(f"| [`{name}`](../ref/{paths[name]}) | {advice} |")
    return "\n".join(lines) + "\n"


def command_index(paths: dict[str, str]) -> str:
    lines = [
        "",
        "## CLI index",
        "",
        "| Command | Step | When to use it |",
        "| --- | --- | --- |",
    ]
    for title, path in paths.items():
        step, advice = USE[title]
        lines.append(
            f"| [`{title}`]({path}) | [{step:02}](../pipeline/{STAGES[step]}.md) | {advice} |"
        )
    return "\n".join(lines) + "\n"
