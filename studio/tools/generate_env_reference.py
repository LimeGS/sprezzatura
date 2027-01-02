#!/usr/bin/env python3
"""Generate and verify the canonical Studio environment variable reference.

Usage:
    python3 studio/tools/generate_env_reference.py [--check]

Runs offline with the Python standard library only (no database, Docker daemon,
GPU, or third-party packages required). Extracts Pydantic ``Settings`` fields
from ``studio/services/api/studio_api/settings.py`` and verifies all ``STUDIO_*``
environment reads across Studio services, packages, Compose, host scripts, and
the native worker.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import re
import sys
from dataclasses import dataclass
from pathlib import Path

STUDIO_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = STUDIO_ROOT.parent
SETTINGS_PATH = STUDIO_ROOT / "services" / "api" / "studio_api" / "settings.py"
API_MAIN_PATH = STUDIO_ROOT / "services" / "api" / "studio_api" / "main.py"
TARGET = STUDIO_ROOT / "docs" / "ENVIRONMENT.md"

_STUDIO_VAR_RE = re.compile(r"\b(STUDIO_[A-Z0-9_]+)\b")
_BRACED_EXPANSION_RE = re.compile(r"\$\{(STUDIO_[A-Z0-9_]+)(?:(:-|-)([^}]*)|(?::\?|\?)[^}]*)?\}")
_BARE_COMPOSE_VAR_RE = re.compile(r"(?<!\$)\$(STUDIO_[A-Z0-9_]+)\b")
_CPP_STUDIO_LITERAL_RE = re.compile(r'"(STUDIO_[A-Z0-9_]+)"')


@dataclass(frozen=True)
class FieldInfo:
    field_name: str
    env_name: str
    type_str: str
    default_str: str


@dataclass(frozen=True)
class VarSpec:
    name: str
    service: str
    type_str: str
    default_str: str
    sources: tuple[str, ...]
    description: str
    code_default: str | None = None


# Descriptions and deployment notes for every Settings field in studio_api/settings.py.
API_FIELD_NOTES: dict[str, str] = {
    "STUDIO_ENV": "Deployment profile (`dev`, `test`, `local-check`, or `production`). `production` enables strict startup checks.",
    "STUDIO_BIND_HOST": "Bind address for `studio-api`. Compose sets `0.0.0.0` inside the container.",
    "STUDIO_WEB_ROOT": "Built frontend directory served by `studio-api` when set.",
    "STUDIO_MCP_ALLOWED_HOSTS": "Comma-separated allowed `Host` headers for `/mcp`.",
    "STUDIO_MCP_ALLOWED_ORIGINS": "Comma-separated allowed browser `Origin` headers for `/mcp`.",
    "STUDIO_DATABASE_URL": "SQLAlchemy database URL. Use PostgreSQL in multi-process deployments.",
    "STUDIO_DATA_ROOT": "Shared root directory for managed data, workspaces, published artifacts, cache, scratch, and native queue.",
    "STUDIO_NATIVE_ONLY": "Require the native C++ worker mode. Production startup fails if disabled.",
    "STUDIO_ENGINE_SHA256": "Lowercase 64-hex SHA-256 digest of the native `sprezzatura` binary. Required for native `/readyz` to return `200`.",
    "STUDIO_ENGINE_CUDA_SHA256": "Lowercase 64-hex SHA-256 digest of the native CUDA field plugin.",
    "STUDIO_ENGINE_SURFACE_CUDA_SHA256": "Lowercase 64-hex SHA-256 digest of the native surface CUDA plugin.",
    "STUDIO_ENGINE_CUDSS_SHA256": "Lowercase 64-hex SHA-256 digest of the cuDSS plugin.",
    "STUDIO_ENGINE_PROVIDER_SHA256": "Lowercase 64-hex SHA-256 digest of the native inference provider binary.",
    "STUDIO_ENGINE_INFERENCE_CUDA": "Request CUDA for queued native inference when approved checkpoints and hardware are present.",
    "STUDIO_ENGINE_ONLINE_FETCH": "Permit online fetch in native engine runs when build support is active.",
    "STUDIO_MANAGED_ROOTS": "Comma-separated subdirectories under `STUDIO_DATA_ROOT` (defaults to `managed-data,workspaces,published,cache,scratch,runtime-registry`).",
    "STUDIO_IMPORT_ROOTS": "Comma-separated allowed roots for `register` imports (defaults to `<STUDIO_DATA_ROOT>/managed-data` and `<STUDIO_DATA_ROOT>/incoming`).",
    "STUDIO_IMPORT_AUTHORIZATION_ROOT": "Base directory inside which operators may authorize read-only import folders.",
    "STUDIO_PREVIEW_URL": "Base URL of the preview (science) service.",
    "STUDIO_PREVIEW_TOKEN": "Shared secret between API and preview. Production requires at least 24 characters, no `dev-` prefix, and a value distinct from `STUDIO_WORKER_TOKEN`.",
    "STUDIO_AUTH_MODE": "Authentication mode (`dev` or `oidc`). Production requires `oidc`.",
    "STUDIO_DEV_USER": "Default user identity in `dev` authentication mode.",
    "STUDIO_DEV_ADMIN": "Grant deployment admin role to the `dev` identity.",
    "STUDIO_OIDC_ISSUER": "OIDC issuer URL. Production requires HTTPS.",
    "STUDIO_OIDC_AUDIENCE": "Expected OIDC token audience. Required in production.",
    "STUDIO_OIDC_JWKS_URL": "Explicit OIDC JWKS URL. Production requires HTTPS (or loopback HTTP).",
    "STUDIO_OIDC_ADMIN_GROUP": "OIDC group name that grants deployment admin role.",
    "STUDIO_CORS_ORIGINS": "Comma-separated allowed CORS browser origins.",
    "STUDIO_WORKER_TOKEN": "Bootstrap token for worker registration. Production requires at least 24 characters, no `dev-` prefix, and a value distinct from `STUDIO_PREVIEW_TOKEN`.",
    "STUDIO_REQUIRE_HTTPS": "Require HTTPS requests. Production requires `1` (`True`).",
    "STUDIO_TRUSTED_PROXY_IPS": "Comma-separated IP addresses or CIDRs whose `X-Forwarded-Proto` header is trusted for HTTPS checks.",
    "STUDIO_RUN_HEARTBEAT_SECONDS": "Expected worker heartbeat interval in seconds.",
    "STUDIO_RUN_STALE_SECONDS": "Silence cutoff in seconds before an active attempt becomes stale.",
    "STUDIO_STOP_GRACE_SECONDS": "Cooperative stop grace window in seconds.",
    "STUDIO_KILL_AFTER_SECONDS": "Grace window in seconds before a force kill.",
    "STUDIO_PLAN_TTL_SECONDS": "Plan validity window in seconds before dispatch.",
    "STUDIO_RETENTION_GRACE_DAYS": "Default retention grace period in days.",
    "STUDIO_MAX_UPLOAD_BYTES": "Maximum single upload size in bytes.",
    "STUDIO_MAX_IMPORT_BYTES": "Maximum import size in bytes.",
    "STUDIO_ALLOW_REMOTE_IMPORTS": "Permit remote URL imports.",
    "STUDIO_REMOTE_IMPORT_ALLOWLIST": "Comma-separated allowed hostnames for remote imports.",
    "STUDIO_LOG_LEVEL": "Minimum log level for API, scheduler, worker, and preview.",
}

# Non-Pydantic STUDIO_* variables read directly from os.environ / env mappings.
NON_PYDANTIC_VARS: tuple[VarSpec, ...] = (
    # API (non-Pydantic)
    VarSpec(
        name="STUDIO_API_PORT",
        service="api",
        type_str="int",
        default_str="`8000`",
        sources=("services/api/studio_api/main.py",),
        description="TCP port for `studio-api`.",
        code_default="8000",
    ),
    VarSpec(
        name="STUDIO_OFFLINE",
        service="api",
        type_str="flag (0 or 1)",
        default_str="`0`",
        sources=("services/api/studio_api/services/capabilities.py",),
        description="Set to `1` to report offline mode in `/v1/capabilities`.",
        code_default="0",
    ),
    # Scheduler
    VarSpec(
        name="STUDIO_SCHEDULER_INTERVAL",
        service="scheduler",
        type_str="float",
        default_str="`2.0`",
        sources=("services/scheduler/studio_scheduler/main.py",),
        description="Scheduler loop interval in seconds. Scheduler also reads API `Settings` (`STUDIO_DATABASE_URL`, `STUDIO_DATA_ROOT`, `STUDIO_ENGINE_SHA256`, `STUDIO_LOG_LEVEL`).",
        code_default="2.0",
    ),
    # Worker
    VarSpec(
        name="STUDIO_API_URL",
        service="worker",
        type_str="str",
        default_str="`http://127.0.0.1:8000`",
        sources=("services/worker/studio_worker/main.py",),
        description="Base URL of `studio-api` for worker registration and claim polling.",
        code_default="http://127.0.0.1:8000",
    ),
    VarSpec(
        name="STUDIO_WORKER_NAME",
        service="worker",
        type_str="str",
        default_str="host name (`socket.gethostname()`)",
        sources=("services/worker/studio_worker/main.py", "services/worker/studio_worker/launcher.py"),
        description="Worker identity registered with the API and applied to container labels.",
    ),
    VarSpec(
        name="STUDIO_WORKER_BOOTSTRAP_TOKEN",
        service="worker",
        type_str="str",
        default_str="unset (falls back to `STUDIO_WORKER_TOKEN`, then `dev-worker-token`)",
        sources=("services/worker/studio_worker/main.py",),
        description="Bootstrap token for worker registration.",
    ),
    VarSpec(
        name="STUDIO_WORKER_POLL_SECONDS",
        service="worker",
        type_str="float",
        default_str="`1.0`",
        sources=("services/worker/studio_worker/main.py",),
        description="Claim poll interval in seconds.",
        code_default="1.0",
    ),
    VarSpec(
        name="STUDIO_WORKER_HEARTBEAT_SECONDS",
        service="worker",
        type_str="float",
        default_str="`5.0`",
        sources=("services/worker/studio_worker/main.py",),
        description="Worker heartbeat cadence in seconds.",
        code_default="5.0",
    ),
    VarSpec(
        name="STUDIO_WORKER_CLAIM_TIMEOUT",
        service="worker",
        type_str="float",
        default_str="`30.0`",
        sources=("services/worker/studio_worker/main.py",),
        description="HTTP timeout in seconds for claim requests.",
        code_default="30.0",
    ),
    VarSpec(
        name="STUDIO_WORKER_API_LOSS_SECONDS",
        service="worker",
        type_str="float",
        default_str="`900`",
        sources=("services/worker/studio_worker/main.py",),
        description="Seconds a running attempt continues while the API stays unreachable before a checkpoint pause.",
        code_default="900",
    ),
    VarSpec(
        name="STUDIO_CUDA_AVAILABLE",
        service="worker",
        type_str="flag (1)",
        default_str="unset (`False`)",
        sources=("services/worker/studio_worker/main.py",),
        description="Set to `1` to advertise CUDA capability on worker registration.",
    ),
    VarSpec(
        name="STUDIO_WORKER_DOCKER",
        service="worker",
        type_str="str",
        default_str="`docker`",
        sources=("services/worker/studio_worker/launcher.py",),
        description="Docker CLI binary name or absolute path.",
        code_default="docker",
    ),
    VarSpec(
        name="STUDIO_WORKER_CONTAINER_IMAGE",
        service="worker",
        type_str="str",
        default_str="unset (required for container jobs)",
        sources=("services/worker/studio_worker/launcher.py", "services/worker/studio_worker/main.py"),
        description="Pinned CLI image for job containers. `STUDIO_ENV=production` requires an `@sha256:` digest.",
    ),
    VarSpec(
        name="STUDIO_WORKER_CONTAINER_MOUNTS",
        service="worker",
        type_str="str",
        default_str='`""` (empty)',
        sources=("services/worker/studio_worker/launcher.py",),
        description="Extra same-path bind mounts as `path[:ro|rw]` entries.",
        code_default="",
    ),
    VarSpec(
        name="STUDIO_WORKER_CONTAINER_USER",
        service="worker",
        type_str="str",
        default_str="`1000:1000`",
        sources=("services/worker/studio_worker/launcher.py",),
        description="`uid:gid` passed to `docker run --user`.",
        code_default="1000:1000",
    ),
    VarSpec(
        name="STUDIO_WORKER_CONTAINER_NETWORK",
        service="worker",
        type_str="str",
        default_str="`none`",
        sources=("services/worker/studio_worker/launcher.py",),
        description="Value for `docker run --network`. Both native and non-native jobs default to `none` when unset; only non-native jobs allow an override.",
        code_default="none",
    ),
    VarSpec(
        name="STUDIO_WORKER_CONTAINER_MEMORY",
        service="worker",
        type_str="str",
        default_str="unset (no limit)",
        sources=("services/worker/studio_worker/launcher.py",),
        description="Optional Docker `--memory` limit per job container (for example `21g`).",
    ),
    VarSpec(
        name="STUDIO_WORKER_CONTAINER_MEMORY_SWAP",
        service="worker",
        type_str="str",
        default_str="unset (no limit)",
        sources=("services/worker/studio_worker/launcher.py",),
        description="Optional Docker `--memory-swap` limit per job container (for example `64g`).",
    ),
    VarSpec(
        name="STUDIO_WORKER_CONTAINER_GPUS",
        service="worker",
        type_str="str",
        default_str="unset (`--gpus` omitted)",
        sources=("services/worker/studio_worker/launcher.py",),
        description="Value for `docker run --gpus` on non-native jobs (for example `all`). Omitted unless explicitly set, and ignored in native mode.",
    ),
    # Preview (science)
    VarSpec(
        name="STUDIO_PREVIEW_HOST",
        service="preview",
        type_str="str",
        default_str="`127.0.0.1`",
        sources=("services/preview/studio_preview/settings.py",),
        description="Bind address for `studio-preview`. Compose sets `0.0.0.0` inside the container.",
        code_default="127.0.0.1",
    ),
    VarSpec(
        name="STUDIO_PREVIEW_PORT",
        service="preview",
        type_str="int",
        default_str="`8010`",
        sources=("services/preview/studio_preview/settings.py",),
        description="TCP port for `studio-preview`.",
        code_default="8010",
    ),
    VarSpec(
        name="STUDIO_PREVIEW_ROOTS",
        service="preview",
        type_str="str",
        default_str='`""` (empty)',
        sources=("services/preview/studio_preview/settings.py",),
        description="Comma-separated extra read-only root directories exposed to `studio-preview` in addition to `STUDIO_DATA_ROOT`.",
        code_default="",
    ),
    VarSpec(
        name="STUDIO_CLI_IMAGE",
        service="preview",
        type_str="str",
        default_str="unset",
        sources=("packages/science/studio_science/probes.py",),
        description="CLI image identifier reported in runtime probes.",
    ),
    # Adapters and contracts
    VarSpec(
        name="STUDIO_MESH_ENGINE",
        service="adapters",
        type_str="Path",
        default_str="`/usr/local/bin/sprezzatura-mesh`",
        sources=("packages/adapters/studio_adapters/native_mesh.py",),
        description="Absolute path to the installed C++ `sprezzatura-mesh` executable.",
    ),
    VarSpec(
        name="STUDIO_CONTRACT_PATH",
        service="adapters",
        type_str="Path",
        default_str="`studio/deploy/candidate/cli-contract.snapshot.json`",
        sources=("packages/contracts/studio_contracts/snapshot.py",),
        description="Path to the frozen CLI contract snapshot.",
    ),
    # Compose, host scripts, and native worker
    VarSpec(
        name="STUDIO_HOST_DATA_ROOT",
        service="deployment",
        type_str="Path",
        default_str="`/srv/winding-field-studio/data`",
        sources=("docker-compose.yml",),
        description="Host directory bind-mounted into Compose containers as `STUDIO_DATA_ROOT`.",
        code_default="/srv/winding-field-studio/data",
    ),
    VarSpec(
        name="STUDIO_WEB_PORT",
        service="deployment",
        type_str="int",
        default_str="`8080`",
        sources=("docker-compose.yml",),
        description="Loopback host TCP port published for the Compose `web` service.",
        code_default="8080",
    ),
    VarSpec(
        name="STUDIO_ENGINE_BIN",
        service="deployment",
        type_str="Path",
        default_str="`<repo>/build/studio/sprezzatura`",
        sources=("tools/install.sh", "tools/local_stack.sh"),
        description="Absolute path to the native `sprezzatura` engine executable used by host installation and local stack scripts.",
    ),
    VarSpec(
        name="STUDIO_ENGINE_CHECKPOINTS",
        service="deployment",
        type_str="JSON array",
        default_str="unset",
        sources=("apps/native/worker.cpp",),
        description="JSON array of lowercase 64-hex SHA-256 strings listing approved inference checkpoints for the native worker. An empty list does not enable inference.",
    ),
)

# Internal per-attempt, test-only, or prefix variables excluded from operator tables.
INTERNAL_VARS: dict[str, str] = {
    "STUDIO_ATTEMPT_ID": "Per-attempt identifier injected by the worker launcher.",
    "STUDIO_OPERATION_ID": "Per-attempt operation identifier injected by the worker launcher.",
    "STUDIO_PROGRESS_PATH": "Per-attempt progress file path injected by the worker launcher.",
    "STUDIO_NATIVE_INPUTS": "Per-attempt JSON map of staged native inputs injected by the API worker service.",
    "STUDIO_NATIVE_CONFIG_SHA256": "Per-attempt SHA-256 digest of the staged native configuration injected by the API worker service.",
    "STUDIO_CUDA_SLIM_SHA256": "Per-attempt CUDA SLIM source digest injected by the API worker service.",
    "STUDIO_EXPECTED_CLI_ID": "Per-attempt locked CLI image ID injected by the API worker service.",
    "STUDIO_TEST_ENGINE": "Test-only engine path fallback used by `studio/Makefile` `test`.",
    "STUDIO_SECRET": "Forbidden environment variable prefix stripped from job environments.",
}


def _eval_default_node(node: ast.expr) -> str:
    """Format a Pydantic Settings default AST expression for documentation."""
    if isinstance(node, ast.Constant):
        if node.value is None:
            return "unset (`None`)"
        if isinstance(node.value, bool):
            return f"`{node.value}`"
        if isinstance(node.value, str):
            return '`""` (empty)' if node.value == "" else f"`{node.value}`"
        return f"`{node.value}`"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Path":
        if len(node.args) == 1 and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            return f"`{node.args[0].value}`"
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.LShift):
        if (
            isinstance(node.left, ast.Constant)
            and isinstance(node.left.value, int)
            and isinstance(node.right, ast.Constant)
            and isinstance(node.right.value, int)
        ):
            total = node.left.value << node.right.value
            if node.right.value == 30:
                return f"`{total}` (`{node.left.value}` GiB)"
            return f"`{total}`"
    return f"`{ast.unparse(node)}`"


def parse_settings(path: Path | None = None) -> tuple[list[FieldInfo], list[str]]:
    """Extract Settings fields and production validation error messages via AST."""
    target = path or SETTINGS_PATH
    tree = ast.parse(target.read_text(encoding="utf-8"), filename=str(target))
    fields: list[FieldInfo] = []
    prod_messages: list[str] = []
    env_prefix = "STUDIO_"

    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name != "Settings":
            continue
        for item in node.body:
            if isinstance(item, ast.Assign):
                for target in item.targets:
                    if (
                        isinstance(target, ast.Name)
                        and target.id == "model_config"
                        and isinstance(item.value, ast.Call)
                    ):
                        for kw in item.value.keywords:
                            if kw.arg == "env_prefix" and isinstance(kw.value, ast.Constant):
                                env_prefix = str(kw.value.value)
            elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                field_name = item.target.id
                if field_name == "model_config" or field_name.startswith("_"):
                    continue
                type_str = ast.unparse(item.annotation)
                default_str = _eval_default_node(item.value) if item.value is not None else "required"
                fields.append(
                    FieldInfo(
                        field_name=field_name,
                        env_name=f"{env_prefix}{field_name.upper()}",
                        type_str=type_str,
                        default_str=default_str,
                    )
                )
            elif isinstance(item, ast.FunctionDef) and item.name == "_production_checks":
                for sub in ast.walk(item):
                    if isinstance(sub, ast.Raise) and isinstance(sub.exc, ast.Call):
                        if sub.exc.args:
                            arg = sub.exc.args[0]
                            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                                prod_messages.append(arg.value)
                            else:
                                prod_messages.append(ast.unparse(arg))
    if not fields:
        raise RuntimeError(f"No Settings fields found in {target}")
    return fields, prod_messages


def _is_env_mapping(node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        return node.id in {"environ", "env", "merged"}
    if isinstance(node, ast.Attribute):
        return node.attr == "environ"
    return False


def _is_os_getenv(node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "getenv"
    if isinstance(node, ast.Attribute):
        return node.attr == "getenv"
    return False


def _strip_hash_comment(line: str) -> str:
    """Strip an unquoted ``#`` comment from a YAML or shell line."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double and ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _literal_expansion_default(op: str | None, value: str | None) -> str | None:
    """Return a literal fallback from ``${VAR:-default}`` / ``${VAR-default}`` when static."""
    if op is None or value is None:
        return None
    if "$" in value or "`" in value:
        return None
    return value


def scan_compose_env_reads(
    path: Path, rel_path: str = "docker-compose.yml"
) -> dict[str, list[tuple[str, int, str | None]]]:
    """Scan a Docker Compose file for ``STUDIO_*`` host environment substitutions."""
    found: dict[str, list[tuple[str, int, str | None]]] = {}
    if not path.exists():
        return found
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = _strip_hash_comment(raw_line)
        covered: list[tuple[int, int]] = []
        for match in _BRACED_EXPANSION_RE.finditer(line):
            covered.append(match.span())
            var_name = match.group(1)
            default_val = _literal_expansion_default(match.group(2), match.group(3))
            found.setdefault(var_name, []).append((rel_path, lineno, default_val))
        for match in _BARE_COMPOSE_VAR_RE.finditer(line):
            start, end = match.span()
            if any(c_start <= start and end <= c_end for c_start, c_end in covered):
                continue
            found.setdefault(match.group(1), []).append((rel_path, lineno, None))
    return found


def scan_shell_env_reads(path: Path, rel_path: str) -> dict[str, list[tuple[str, int, str | None]]]:
    """Scan a shell script for ``STUDIO_*`` variable references and literal fallbacks."""
    found: dict[str, list[tuple[str, int, str | None]]] = {}
    if not path.exists():
        return found
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = _strip_hash_comment(raw_line)
        covered: list[tuple[int, int]] = []
        for match in _BRACED_EXPANSION_RE.finditer(line):
            covered.append(match.span())
            var_name = match.group(1)
            default_val = _literal_expansion_default(match.group(2), match.group(3))
            found.setdefault(var_name, []).append((rel_path, lineno, default_val))
        for match in _STUDIO_VAR_RE.finditer(line):
            start, end = match.span()
            if any(c_start <= start and end <= c_end for c_start, c_end in covered):
                continue
            found.setdefault(match.group(1), []).append((rel_path, lineno, None))
    return found


def _strip_cpp_comments(source: str) -> str:
    """Remove C++ ``//`` and ``/* ... */`` comments while preserving line numbers and strings."""
    out: list[str] = []
    i = 0
    n = len(source)
    in_string = False
    in_char = False
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if in_char:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == "'":
                in_char = False
            i += 1
            continue
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (source[i] == "*" and source[i + 1] == "/"):
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(i + 2, n)
            continue
        if ch == '"':
            in_string = True
        elif ch == "'":
            in_char = True
        out.append(ch)
        i += 1
    return "".join(out)


def scan_cpp_env_reads(
    path: Path, rel_path: str = "apps/native/worker.cpp"
) -> dict[str, list[tuple[str, int, str | None]]]:
    """Scan a C++ source file for ``"STUDIO_*"`` environment variable string literals."""
    found: dict[str, list[tuple[str, int, str | None]]] = {}
    if not path.exists():
        return found
    cleaned = _strip_cpp_comments(path.read_text(encoding="utf-8"))
    for lineno, line in enumerate(cleaned.splitlines(), start=1):
        for match in _CPP_STUDIO_LITERAL_RE.finditer(line):
            found.setdefault(match.group(1), []).append((rel_path, lineno, None))
    return found


def _merge_reads(
    target: dict[str, list[tuple[str, int, str | None]]],
    extra: dict[str, list[tuple[str, int, str | None]]],
) -> None:
    for var_name, locations in extra.items():
        target.setdefault(var_name, []).extend(locations)


def _index_or_fallbacks(tree: ast.AST) -> dict[int, str]:
    """Map ``ast.Call`` node IDs to immediate string literal fallbacks in ``or`` expressions."""
    fallbacks: dict[int, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            for left, right in zip(node.values, node.values[1:], strict=False):
                if isinstance(left, ast.Call) and isinstance(right, ast.Constant) and isinstance(right.value, str):
                    fallbacks[id(left)] = right.value
    return fallbacks


def scan_studio_env_reads(
    studio_root: Path | None = None,
    repo_root: Path | None = None,
) -> dict[str, list[tuple[str, int, str | None]]]:
    """Scan Python services/packages plus Compose, host scripts, and native worker for STUDIO_* reads.

    Returns a mapping: var_name -> list of (relative_path, lineno, literal_default_or_None).
    """
    root = studio_root or STUDIO_ROOT
    repo = repo_root or root.parent
    found: dict[str, list[tuple[str, int, str | None]]] = {}
    for base in (root / "services", root / "packages"):
        if not base.exists():
            continue
        for py_file in sorted(base.rglob("*.py")):
            rel = py_file.relative_to(root)
            if "tests" in rel.parts or py_file.name.startswith("test_"):
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            or_fallbacks = _index_or_fallbacks(tree)
            rel_posix = rel.as_posix()
            for node in ast.walk(tree):
                var_name: str | None = None
                default_val: str | None = None
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Attribute) and node.func.attr in {"get", "setdefault"}:
                        if _is_env_mapping(node.func.value) and node.args:
                            first = node.args[0]
                            if (
                                isinstance(first, ast.Constant)
                                and isinstance(first.value, str)
                                and first.value.startswith("STUDIO_")
                            ):
                                var_name = first.value
                                if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                                    if isinstance(node.args[1].value, str):
                                        default_val = node.args[1].value
                                if (default_val is None or default_val == "") and id(node) in or_fallbacks:
                                    default_val = or_fallbacks[id(node)]
                    elif _is_os_getenv(node.func) and node.args:
                        first = node.args[0]
                        if (
                            isinstance(first, ast.Constant)
                            and isinstance(first.value, str)
                            and first.value.startswith("STUDIO_")
                        ):
                            var_name = first.value
                            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                                if isinstance(node.args[1].value, str):
                                    default_val = node.args[1].value
                            if (default_val is None or default_val == "") and id(node) in or_fallbacks:
                                default_val = or_fallbacks[id(node)]
                elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
                    if _is_env_mapping(node.value):
                        key = node.slice
                        if (
                            isinstance(key, ast.Constant)
                            and isinstance(key.value, str)
                            and key.value.startswith("STUDIO_")
                        ):
                            var_name = key.value
                if var_name is not None:
                    found.setdefault(var_name, []).append((rel_posix, getattr(node, "lineno", 0), default_val))

    _merge_reads(found, scan_compose_env_reads(root / "docker-compose.yml", "docker-compose.yml"))
    _merge_reads(found, scan_shell_env_reads(root / "tools" / "install.sh", "tools/install.sh"))
    _merge_reads(found, scan_shell_env_reads(root / "tools" / "local_stack.sh", "tools/local_stack.sh"))
    _merge_reads(found, scan_cpp_env_reads(repo / "apps" / "native" / "worker.cpp", "apps/native/worker.cpp"))
    return found


def verify_readyz_engine_sha256(path: Path | None = None) -> bool:
    """Verify that studio_api/main.py checks engine_sha256 in readyz."""
    target = path or API_MAIN_PATH
    source = target.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(target))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "readyz":
            return "engine_sha256" in ast.unparse(node) and "native_only" in ast.unparse(node)
    return False


def validate_inventory(
    settings_fields: list[FieldInfo],
    scanned_reads: dict[str, list[tuple[str, int, str | None]]],
) -> list[str]:
    """Validate that code and generator metadata match with zero undocumented or stale variables."""
    errors: list[str] = []

    settings_names = {f.env_name for f in settings_fields}
    non_pydantic_by_name = {v.name: v for v in NON_PYDANTIC_VARS}
    all_documented = settings_names | set(non_pydantic_by_name)
    all_known = all_documented | set(INTERNAL_VARS)

    # 1. Every Settings field must have a note in API_FIELD_NOTES, and no stale notes may remain.
    missing_notes = sorted(settings_names - set(API_FIELD_NOTES))
    stale_notes = sorted(set(API_FIELD_NOTES) - settings_names)
    for name in missing_notes:
        errors.append(f"undocumented Settings field: {name} (add to API_FIELD_NOTES in generate_env_reference.py)")
    for name in stale_notes:
        errors.append(f"stale API_FIELD_NOTES entry not in Settings: {name}")

    # 2. Every STUDIO_* read in services/packages must be documented or allowlisted as internal.
    for var_name, locations in sorted(scanned_reads.items()):
        if var_name not in all_known:
            locs = ", ".join(f"{p}:{ln}" for p, ln, _ in locations)
            errors.append(
                f"undocumented STUDIO_* variable read in code: {var_name} ({locs}); "
                "add it to NON_PYDANTIC_VARS or INTERNAL_VARS and regenerate studio/docs/ENVIRONMENT.md"
            )

    # 3. Every NON_PYDANTIC_VARS entry must still exist in its declared source files, and match literal defaults.
    for spec in NON_PYDANTIC_VARS:
        if spec.name in settings_names:
            errors.append(f"{spec.name} is already a Settings field; remove duplicate from NON_PYDANTIC_VARS")
        reads = scanned_reads.get(spec.name, [])
        if not reads:
            errors.append(
                f"documented variable no longer read in code: {spec.name} (expected in {', '.join(spec.sources)})"
            )
            continue
        read_files = {p for p, _, _ in reads}
        for declared in spec.sources:
            if declared not in read_files:
                errors.append(f"documented variable {spec.name} not found in declared source {declared}")
        if spec.code_default is not None:
            observed_defaults = {d for p, _, d in reads if p in spec.sources and d is not None}
            if not observed_defaults:
                errors.append(
                    f"default missing for {spec.name}: generator expects {spec.code_default!r}, "
                    f"but no literal default was found in {', '.join(spec.sources)}"
                )
            elif spec.code_default not in observed_defaults:
                errors.append(
                    f"default mismatch for {spec.name}: generator expects {spec.code_default!r}, "
                    f"code uses {sorted(observed_defaults)!r}"
                )

    # 4. Verify native /readyz still requires engine_sha256.
    if not verify_readyz_engine_sha256():
        errors.append("studio_api/main.py readyz no longer references native_only and engine_sha256")

    return errors


def _format_table(rows: list[tuple[str, str, str, str]]) -> list[str]:
    lines = [
        "| Variable | Type | Default | Description |",
        "| --- | --- | --- | --- |",
    ]
    for name, type_str, default_str, desc in rows:
        safe_type = type_str.replace("|", "\\|")
        safe_default = default_str.replace("|", "\\|")
        safe_desc = desc.replace("|", "\\|")
        lines.append(f"| `{name}` | `{safe_type}` | {safe_default} | {safe_desc} |")
    return lines


def render(settings_fields: list[FieldInfo]) -> str:
    """Render the canonical studio/docs/ENVIRONMENT.md Markdown document."""
    api_rows: list[tuple[str, str, str, str]] = []
    for field in settings_fields:
        api_rows.append((field.env_name, field.type_str, field.default_str, API_FIELD_NOTES[field.env_name]))
    for spec in NON_PYDANTIC_VARS:
        if spec.service == "api":
            api_rows.append((spec.name, spec.type_str, spec.default_str, spec.description))

    scheduler_rows = [
        (spec.name, spec.type_str, spec.default_str, spec.description)
        for spec in NON_PYDANTIC_VARS
        if spec.service == "scheduler"
    ]
    worker_rows = [
        (spec.name, spec.type_str, spec.default_str, spec.description)
        for spec in NON_PYDANTIC_VARS
        if spec.service == "worker"
    ]
    preview_rows = [
        (spec.name, spec.type_str, spec.default_str, spec.description)
        for spec in NON_PYDANTIC_VARS
        if spec.service == "preview"
    ]
    adapter_rows = [
        (spec.name, spec.type_str, spec.default_str, spec.description)
        for spec in NON_PYDANTIC_VARS
        if spec.service == "adapters"
    ]
    deployment_rows = [
        (spec.name, spec.type_str, spec.default_str, spec.description)
        for spec in NON_PYDANTIC_VARS
        if spec.service == "deployment"
    ]
    internal_rows = [(name, "internal", "worker/API-injected", desc) for name, desc in sorted(INTERNAL_VARS.items())]

    lines = [
        "<!-- Generated by studio/tools/generate_env_reference.py. Do not edit by hand. -->",
        "",
        "# Studio environment variables",
        "",
        "This reference lists every active `STUDIO_*` environment variable read by Studio services, packages, Compose, host scripts, and the native worker.",
        "Regenerate this document with `python3 studio/tools/generate_env_reference.py` after configuration changes.",
        "For native engine and CLI variables (`SPREZZATURA_*`, `WF_*`), see [Runtime environment variables](https://limegs.github.io/sprezzatura/ref/environment/).",
        "",
        "## Production and native readiness rules",
        "",
        "When `STUDIO_ENV=production`, `studio-api` refuses startup unless all checks below pass:",
        "",
        "- `STUDIO_NATIVE_ONLY` remains enabled (`True` / `1`).",
        "- `STUDIO_AUTH_MODE` equals `oidc`.",
        "- `STUDIO_OIDC_ISSUER` and `STUDIO_OIDC_AUDIENCE` are non-empty, and OIDC endpoints use HTTPS.",
        "- `STUDIO_REQUIRE_HTTPS` equals `1` (`True`).",
        "- `STUDIO_WORKER_TOKEN` and `STUDIO_PREVIEW_TOKEN` are distinct strings of at least 24 characters with no `dev-` prefix.",
        "",
        "When `STUDIO_NATIVE_ONLY` equals `True`, `/readyz` returns `200` only when all checks below pass:",
        "",
        "- The database responds and `STUDIO_DATA_ROOT` exists.",
        "- `STUDIO_ENGINE_SHA256` contains a valid 64-character lowercase SHA-256 digest.",
        "- The native worker reports `ONLINE` with a compatible runtime.",
        "",
        "## API service (`studio-api`)",
        "",
        "Defined in `studio/services/api/studio_api/settings.py`, `studio/services/api/studio_api/main.py`, and `studio/services/api/studio_api/services/capabilities.py`.",
        "",
        *_format_table(api_rows),
        "",
        "## Scheduler service (`studio-scheduler`)",
        "",
        "Defined in `studio/services/scheduler/studio_scheduler/main.py`.",
        "",
        *_format_table(scheduler_rows),
        "",
        "## Worker service (`studio-worker`)",
        "",
        "Defined in `studio/services/worker/studio_worker/main.py` and `studio/services/worker/studio_worker/launcher.py`.",
        "The worker also reads shared `STUDIO_ENV`, `STUDIO_DATA_ROOT`, `STUDIO_WORKER_TOKEN`, and `STUDIO_LOG_LEVEL`.",
        "",
        *_format_table(worker_rows),
        "",
        "## Preview service (`studio-preview`)",
        "",
        "Defined in `studio/services/preview/studio_preview/settings.py` and `studio/packages/science/studio_science/probes.py`.",
        "The preview service also reads shared `STUDIO_DATA_ROOT`, `STUDIO_PREVIEW_TOKEN`, `STUDIO_LOG_LEVEL`, and `STUDIO_ENGINE_SHA256`.",
        "",
        *_format_table(preview_rows),
        "",
        "## Adapters and contracts",
        "",
        "Defined in `studio/packages/adapters/studio_adapters/native_mesh.py` and `studio/packages/contracts/studio_contracts/snapshot.py`.",
        "",
        *_format_table(adapter_rows),
        "",
        "## Deployment, host scripts, and native worker",
        "",
        "Defined in `studio/docker-compose.yml`, `studio/tools/install.sh`, `studio/tools/local_stack.sh`, and `apps/native/worker.cpp`.",
        "",
        *_format_table(deployment_rows),
        "",
        "## Internal runtime variables",
        "",
        "Do not set these variables in operator configuration.",
        "The worker launcher, API worker service, or test harness injects them per attempt or enforces them as security prefixes.",
        "",
        *_format_table(internal_rows),
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail when code and studio/docs/ENVIRONMENT.md are out of sync",
    )
    args = parser.parse_args(argv)

    settings_fields, _ = parse_settings()
    scanned_reads = scan_studio_env_reads()
    errors = validate_inventory(settings_fields, scanned_reads)
    if errors:
        for err in errors:
            print(f"env-reference error: {err}", file=sys.stderr)
        return 1

    rendered = render(settings_fields)
    if args.check:
        current = TARGET.read_text(encoding="utf-8") if TARGET.exists() else ""
        if current != rendered:
            diff = "".join(
                difflib.unified_diff(
                    current.splitlines(keepends=True),
                    rendered.splitlines(keepends=True),
                    fromfile=str(TARGET.relative_to(STUDIO_ROOT.parent)),
                    tofile="generated",
                )
            )
            print(
                f"stale environment reference: run python3 studio/tools/generate_env_reference.py ({TARGET})",
                file=sys.stderr,
            )
            if diff:
                print(diff, file=sys.stderr)
            return 1
        print("studio environment reference is up to date")
        return 0

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(rendered, encoding="utf-8")
    print(f"wrote {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
