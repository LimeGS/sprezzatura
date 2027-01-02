"""Resolve a CLI option in the context of its subcommand, not just its spelling."""

from recipe_options import INLINE
from reconstruction_options import RECONSTRUCTION

Row = tuple[str, str, str]
EVENTS = {"monitor", "logs", "report"}
STREAMS = {"winding", "fibres"}
PREPARED = {"prepared build", "prepared mesh", "prepared render", "prepared surfaces"}
EXISTING = {
    "verify",
    "prepared verify",
    "status",
    "resume",
    "prepared resume",
    "scroll verify",
}
OPTIONAL = "Optional"
REQUIRED = "Required"
SWITCH = "Switch without a value"
COMMON: dict[str, Row] = {
    "until": (
        "One of `prepare`, `field`, `mesh`, `flatten`, `render`",
        "End of route",
        "Choose a stage in the plan. Inspect its receipt before you resume. Do not use a manual step number.",
    ),
    "iterations": (
        "Integer 0–1000000",
        "Configured budget",
        "Set the absolute target for a persistent solve. Count sweeps for Schwarz. Never select a target below the committed cursor.",
    ),
    "sweeps": (
        "Integer 0–1000000",
        "Solver maxiter",
        "Select a global sweep target for this call. Increase it for continuation. Do not rewind the stored cursor.",
    ),
    "keep-sweeps": (
        "Positive integer",
        "Retain all fields",
        "Limit disk use with the removal of older sweep fields. Omit this option if you need the earlier fields for comparison.",
    ),
    "interval": (
        "0.05–3600 seconds",
        "5",
        "Poll less often on slow storage. A single snapshot does not need a polling delay.",
    ),
    "log": (
        "Path to an event log",
        "Alternative to `--output`",
        "If you disable the automatic log path or move the JSONL file, specify its path here.",
    ),
    "attempt": (
        "Positive integer or `all`",
        "Latest attempt",
        "Choose the attempt number to isolate a restart. Use all for the full history.",
    ),
    "stage": (
        "Exact name of the stage in the event",
        "All stages",
        "Copy the stage name from an event. The teaching stages do not define these names.",
    ),
    "component": (
        "Component prefix",
        "All components",
        "Use a common prefix to trace related events across stages.",
    ),
    "level": (
        "`DEBUG`, `INFO`, `WARN`, `ERROR`, `CRITICAL`, `OFF`",
        "`DEBUG`",
        "Set the minimum severity. Names ignore case. WARNING, FATAL and NONE are aliases for WARN, CRITICAL and OFF.",
    ),
    "heartbeats": (
        SWITCH,
        "Off",
        "Include heartbeat telemetry in text output to diagnose stalls.",
    ),
    "json": (
        SWITCH,
        "Text",
        "Select JSON Lines for a log reader. Preserve the original timestamps.",
    ),
    "tool": (
        "Studio tool name",
        REQUIRED,
        "Use the exact name returned by remote list for the configured identity.",
    ),
    "file": (
        "Path to a JSON object",
        "No file",
        "Use for structured tool arguments instead of shell quoting. Omit `--arguments`.",
    ),
    "arguments": (
        "JSON object string",
        "Empty object if no file",
        "Use for short requests. Quote the JSON for the shell. Omit `--file`.",
    ),
    "correlation": (
        "Single HTTP header value",
        OPTIONAL,
        "Supply a request identifier to correlate Studio logs. Keep credentials out of this value.",
    ),
    "root": (
        "Worker directory",
        REQUIRED,
        "Choose the private project root authorized for this worker.",
    ),
    "queue": (
        "Queue subdirectory",
        "Alternative to assignment",
        "Use the private queue for repeated dispatch. Select only a directory under the worker root.",
    ),
    "assignment": (
        "Job JSON path",
        "Alternative to queue",
        "Use a single validated assignment for one direct execution.",
    ),
    "online": (
        SWITCH,
        "Offline",
        "Allow network transfers only with a pinned manifest and an online build. Keep offline mode for staged inputs.",
    ),
    "factor": (
        "Positive integer",
        REQUIRED,
        "Use an untextured mesh. Increase the reduction factor to reduce detail. Examine the resulting faces.",
    ),
    "collar": (
        "Finite fraction ≥0",
        "0.25",
        "Set the width around a handle cut. Start with the default. Check how much surface remains.",
    ),
    "input": (
        "Path to a triangle OBJ",
        REQUIRED,
        "Use a copy of the intended mesh. Retain the original for comparison.",
    ),
    "precision-profile": (
        "Profile file path",
        "Inherited profile if set",
        "Select a validated profile for this checkpoint. Omit for the standard worker policy.",
    ),
    "checkpoint": (
        "Path to model weights",
        REQUIRED,
        "Match the checkpoint to the provider and model. Verify its digest before inference.",
    ),
    "engine": (
        "`native`",
        "`native`",
        "Only needed for compatibility with explicit engine selection. Omit for the standalone executable.",
    ),
}
PREFIX: dict[str, Row] = {
    "spill-rows": (
        SWITCH,
        "Off",
        "Page rows and vectors when resident storage is insufficient. Use Jacobi PCG or Schwarz.",
    ),
    "events": (
        SWITCH,
        "Off",
        "Request progress on solve, resume or resume-to. PCG also publishes each iteration to disk. Keep standard error separate from the result.",
    ),
    "amg": (
        SWITCH,
        "Off",
        "Use resident smoothed aggregation for supported grounded graphs. Omit all block controls and spill mode.",
    ),
    "block-size": (
        "Positive node count ≤16777216",
        "No blocks",
        "Choose Schwarz for block sweeps. Stay within the problem size. Examine the schedule before you increase workers.",
    ),
    "workers": (
        "Integer 1–32",
        "1",
        "Requires a block size. Increase only if the schedule permits independent work.",
    ),
    "coarse-factor": (
        "Integer 2–65536",
        "Off",
        "Requires a block size. Add a coarse correction to address long-range error on a compatible grid.",
    ),
}
ACTIONS = {
    "inspect": "Read the problem dimensions and identity before you solve.",
    "plan": "Estimate resource requirements with the selected options.",
    "canonical": "Write the canonical problem representation to standard output.",
    "schedule": "List exclusive batch ends for a selected block size.",
    "solve": "Start a new session. Give the iteration or sweep budget.",
    "resume": "Add a budget to the current cursor. Avoid a blind retry after an uncertain result.",
    "resume-to": "Select an absolute target for repeatable continuation. Do not rewind.",
    "verify": "Examine the session against the original input before reuse.",
    "snapshot": "Read the saved state without a restart.",
    "seed": "Initialize a session from a compatible seed. Omit the events switch.",
    "restart": "Start a new directory from a selected source generation. Retain the source directory.",
}


def resolve(command: str, name: str, inline: bool, spec: dict | None = None) -> Row:
    if command in RECONSTRUCTION and name in RECONSTRUCTION[command]:
        return RECONSTRUCTION[command][name]
    if name == "config":
        if inline:
            return (
                "Native or inline JSON path",
                "Alternative to inline flags",
                "Use a file for reproducibility, complex geometry or separate input frames. Do not mix it with inline recipe options.",
            )
        if command == "scroll verify":
            return (
                "Solve recipe path",
                "Merge verification",
                "Supply the solve recipe to check global sweeps. Omit the chunk setting for this route.",
            )
        return (
            "JSON file path",
            REQUIRED,
            "Use the input document for this operation. Read the linked procedure for its schema and path base.",
        )
    if name == "output":
        if command == "winding":
            return (
                "Existing plan directory",
                REQUIRED,
                "Use the directory that contains winding-surface/PLAN.json. Retain the published window records.",
            )
        if command in EVENTS:
            return (
                "Workflow directory",
                "Alternative to log",
                "Select the workspace to resolve its event log. Supply only one log source.",
            )
        if command in EXISTING:
            return (
                "Existing workspace",
                REQUIRED,
                "Use the original path. Do not move or edit committed inputs or receipts.",
            )
        if command in {
            "scroll prepare",
            "scroll solve",
            "scroll run",
            "scroll tiles",
            "sheets",
        }:
            return (
                "Workspace path",
                REQUIRED,
                "Start with an unused path. Reuse a workspace only under the continuation rules for this command.",
            )
        return (
            "Destination path",
            REQUIRED,
            "Choose a new name under an existing directory. Keep outputs separate from inputs.",
        )
    if inline and name in INLINE:
        return INLINE[name]
    if name == "chunk":
        if command == "scroll verify":
            return (
                "Integer 1–65536",
                "32",
                "Choose a smaller chunk for merge verification under memory pressure. Incompatible with the solve recipe.",
            )
        return (
            "Integer 1–65536",
            "No block verification",
            "Use streamed verification only for a solved grid. Reduce the chunk to limit working storage.",
        )
    if name == "source":
        return (
            {
                "inspect": "Array path",
                "hash": "File or directory",
                "verify-tifxyz": "TIFXYZ directory",
            }[command],
            REQUIRED,
            "Supply the existing product. Keep it unchanged during the check.",
        )
    if name == "component" and command == "build-pyramid":
        return (
            "Component directory",
            REQUIRED,
            "Select the rendered component that supplies the original resolution.",
        )
    if name == "once":
        return (
            SWITCH,
            "Off",
            "Process one queue request. Use only with a queue."
            if command == "worker"
            else "Return a single JSON snapshot and exit.",
        )
    if name == "device":
        return (
            "`auto` (1–16 visible GPUs) or 1–16 nonempty comma-separated device names such as `cpu` or `cuda:0,cuda:1`. Repeats permitted"
            if command in STREAMS
            else "`cpu` or `cuda:N`. Use decimal N from 0 to 2147483647. Omit initial zeros",
            "`cpu`",
            "Start on CPU. For `sprezzatura-nn`, use `cpu` or `cuda:N` with one to three digits. CUDA requires a compatible build. Compare outputs before you increase concurrency.",
        )
    if name == "provider":
        return (
            "Executable path",
            "Environment or installed worker" if command in STREAMS else REQUIRED,
            "Select a trusted provider by absolute path. Confirm its model protocol before execution.",
        )
    if name == "model":
        return (
            "`winding-surface`, `sd2`"
            + (", `fibre-maps`" if command == "infer-tiles" else ""),
            REQUIRED,
            "Select the model family supported by the checkpoint and provider. Only tiled inference accepts fibre maps.",
        )
    if name == "iterations" and command == "scroll tiles":
        return (
            "Integer 0–1000000",
            "Recipe budget",
            "Supply a budget for persistent tile solves or a global solve. Omit for resident local solves.",
        )
    if name == "iterations" and command == "sheets":
        return (
            "Integer 0–1000000",
            "Recipe budget",
            "Limit the persistent shared solve. Omit for resident processing.",
        )
    if name in COMMON:
        return COMMON[name]
    if spec is not None:
        kind = spec.get("type", "value")
        choices = spec.get("enum", [])
        domain = " or ".join(f"`{value}`" for value in choices) if choices else kind
        default = (
            str(spec["default"])
            if "default" in spec
            else (REQUIRED if spec.get("required") else OPTIONAL)
        )
        advice = spec.get("description", "Use the value accepted by this command.")
        return domain, default, advice
    raise KeyError(name)
