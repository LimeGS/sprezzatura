"""Adapter contract shared by every frozen CLI operation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Issue:
    code: str
    message: str
    field_path: str | None = None
    reason_details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "message": self.message,
            "field_path": self.field_path,
            "reason_details": self.reason_details,
        }


@dataclass
class Capabilities:
    python_executable: str | None
    cli_executable: str | None
    cuda_available: bool
    runtime_profiles: dict[str, dict] = field(default_factory=dict)
    managed_roots: list[str] = field(default_factory=list)
    native_tools: dict[str, str | None] = field(default_factory=dict)
    online: bool = True
    reason: str | None = None
    mps_available: bool = False


@dataclass
class PreflightResult:
    errors: list[Issue] = field(default_factory=list)
    warnings: list[Issue] = field(default_factory=list)
    runtime_requirements: dict[str, Any] = field(default_factory=dict)
    effective_defaults: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


@dataclass
class CompiledCommand:
    argv: list[str]
    env: dict[str, str]
    output_path: str | None
    writes: list[str]
    effective_parameters: dict[str, Any]
    parameter_digest: str
    stable_namespace: str
    modules: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "argv": list(self.argv),
            "env": dict(self.env),
            "output_path": self.output_path,
            "writes": list(self.writes),
            "effective_parameters": self.effective_parameters,
            "parameter_digest": self.parameter_digest,
            "stable_namespace": self.stable_namespace,
            "modules": list(self.modules),
            "notes": list(self.notes),
        }


@dataclass
class Publication:
    relative_path: str
    sha256: str
    bytes: int
    kind: str
    schema: str | None
    verified: bool
    raw_interpretation: dict[str, Any] | None = None
    reason: str | None = None


@dataclass
class Observation:
    execution_state: str
    requested_goal: str | None
    publication_state: str
    numerical_state: str
    physical_review: str
    progress: dict[str, Any]
    publications: list[Publication]
    receipts: dict[str, Any]
    reason: str | None = None


class OperationAdapter:
    """One operation (or one variant of a root operation)."""

    operation_id: str
    contract: dict
    workspace_policy = "optional"  # new | existing | readonly | optional
    supports_stop = False
    recovery_actions: tuple[str, ...] = ()

    def __init__(self, contract: dict) -> None:
        self.runtime_identity: dict | None = None
        self.contract = contract
        self.operation_id = contract["operation_id"]

    # -- contract -------------------------------------------------------
    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                name: _json_schema(spec)
                for name, spec in self.contract["parameters"].items()
                if name in self.contract["positionals"]
            },
            "required": [
                name
                for name, spec in self.contract["parameters"].items()
                if name in self.contract["positionals"] and spec.get("required")
            ],
            "additionalProperties": False,
        }

    def parameter_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {name: _json_schema(spec) for name, spec in self.contract["parameters"].items()},
            "required": [name for name, spec in self.contract["parameters"].items() if spec.get("required")],
            "additionalProperties": False,
        }

    def compatibility_rules(self) -> list[dict]:
        return []

    def runtime_requirements(self, parameters: dict) -> dict:
        device = str(parameters.get("device") or "cpu").split(":")[0]
        from .field_rules import requires_cuda_slim

        requirements = {"runtime_profile": device, "cuda": device == "cuda", "mps": device == "mps", "native_tools": []}
        if self.operation_id.startswith("wf.prepared_") and parameters.get("engine") == "native":
            requirements["native_tools"] = ["sprezzatura-native"]
        if requires_cuda_slim(self.operation_id, parameters):
            requirements["slim_backend"] = "cuda-resident-fp64-v1"
        return requirements

    # -- lifecycle ------------------------------------------------------
    def preflight(self, request: dict, capabilities: Capabilities) -> PreflightResult:
        from .generic import validate_parameters

        result = validate_parameters(self, request)
        from .field_rules import field_rule_issues, surface_rule_issues

        result.errors.extend(field_rule_issues(self.operation_id, request, capabilities))
        result.errors.extend(surface_rule_issues(self.operation_id, request))
        if self.operation_id.startswith("wf.tifxyz_build") and not capabilities.native_tools.get("c++"):
            result.errors.append(Issue("TOOL_UNAVAILABLE", "no C++ compiler registered", "compiler"))
        if (
            self.operation_id == "wf.tifxyz_build"
            and request.get("backend") == "cuda"
            and not capabilities.native_tools.get("nvcc")
        ):
            result.errors.append(Issue("TOOL_UNAVAILABLE", "no CUDA compiler registered", "compiler"))
        requirements = self.runtime_requirements(request)
        result.runtime_requirements = requirements
        if requirements.get("cuda") and not capabilities.cuda_available:
            result.errors.append(
                Issue("ACCELERATOR_UNAVAILABLE", "CUDA was requested but is not usable in the CLI runtime")
            )
        if requirements.get("mps") and not capabilities.mps_available:
            result.errors.append(
                Issue("ACCELERATOR_UNAVAILABLE", "MPS was requested but is not usable in the CLI runtime")
            )
        if self.contract.get("execution") == "module":
            if not capabilities.python_executable:
                result.errors.append(Issue("RUNTIME_UNAVAILABLE", "no winding-field CLI Python runtime registered"))
        elif not capabilities.cli_executable:
            result.errors.append(Issue("RUNTIME_UNAVAILABLE", "winding-field executable is not registered"))
        if not capabilities.online and _requests_remote(request):
            result.errors.append(
                Issue("OFFLINE_REMOTE_SOURCE", "offline mode cannot resolve a remote source", "source")
            )
        output = request.get("output") or request.get("run")
        sentinel = output == "$OUTPUT" or str(output).startswith("$OUTPUT/")
        if self.workspace_policy in {"existing", "readonly"} and output and not sentinel:
            path = Path(str(output))
            if not path.exists():
                result.errors.append(Issue("OUTPUT_MISSING", "the referenced workspace does not exist", "output"))
        if self.workspace_policy == "new" and output and not sentinel and Path(str(output)).exists():
            result.errors.append(
                Issue("OUTPUT_EXISTS", "a new operation requires a path that does not exist", "output")
            )
        if capabilities.managed_roots and output and not sentinel:
            root = Path(str(output)).expanduser().resolve()
            if not any(root.is_relative_to(Path(item).expanduser().resolve()) for item in capabilities.managed_roots):
                result.errors.append(
                    Issue(
                        "OUTSIDE_MANAGED_ROOT",
                        "workspace must live inside a managed storage root",
                        "output",
                        {"managed_roots": capabilities.managed_roots},
                    )
                )
        return result

    def compile(self, frozen_request: dict, stable_namespace: str) -> CompiledCommand:
        from .generic import compile_parameters

        return compile_parameters(self, frozen_request, stable_namespace)

    def observe(self, workspace: Path, attempt: dict | None = None) -> Observation:
        from .publications import observe_workspace

        return observe_workspace(workspace, self, attempt or {})

    # -- studio metadata ------------------------------------------------
    def coverage(self) -> dict:
        return {
            "operation_id": self.operation_id,
            "adapter": type(self).__name__,
            "endpoint": "/v1/runs",
            "screen": "New Run",
            "tests": "tests/contract/test_adapters.py",
            "evidence": "frozen contract; compile + preflight tested",
            "implementation_status": "IMPLEMENTED",
            "runtime_qualification": "UNQUALIFIED",
        }


ARGPARSE_SUPPRESS = "==SUPPRESS=="


def _json_schema(spec: dict) -> dict:
    kind = spec.get("value_kind")
    schema: dict[str, Any] = {"title": spec["dest"]}
    if spec.get("help"):
        schema["description"] = spec["help"]
    if spec.get("choices"):
        choices = list(spec["choices"])
        # Integer choices (--field-colours 0|8, downsample factors) stay integers.
        integer = all(type(item) is int for item in choices)
        schema.update(type="integer" if integer else "string", enum=choices)
    elif kind == "int":
        schema["type"] = "integer"
    elif kind == "float":
        schema["type"] = "number"
    elif kind == "bool":
        schema["type"] = "boolean"
    elif kind == "roi_zyx_half_open":
        schema.update(type="array", items={"type": "integer"}, minItems=6, maxItems=6)
    elif kind in {"float_list", "int_list"}:
        schema.update(type="array", items={"type": "number" if kind == "float_list" else "integer"})
        width = spec.get("nargs")
        if isinstance(width, int) and spec.get("action") != "append":
            schema.update(minItems=width, maxItems=width)
        elif width == "+":
            schema.update(minItems=1)
    elif kind == "list":
        schema.update(type="array", items={"type": "string"})
    else:
        schema["type"] = "string"
    if spec.get("nargs") in {"+", "*"} and "type" not in schema:
        schema.update(type="array", items={"type": "string"})
    # argparse.SUPPRESS means "unset: the CLI config resolves it"; it is not a value.
    if "default" in spec and spec["default"] is not None and spec["default"] != ARGPARSE_SUPPRESS:
        schema["default"] = spec["default"]
    return schema


def _requests_remote(request: dict) -> bool:
    source = str(request.get("source") or request.get("lasagna_input") or "")
    return source.startswith(("http://", "https://", "s3://"))
