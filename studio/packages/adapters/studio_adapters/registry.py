"""Adapter registry built from the frozen contract."""

from __future__ import annotations

from functools import lru_cache

from studio_contracts.snapshot import load_contract

from .base import OperationAdapter

NEW = {
    "wf.run",
    "wf.demo",
    "wf.join_ranges",
    "wf.calibrate_spiral",
    "wf.correct_field",
    "wf.extract_spiral",
    "wf.cut_range",
}
MUTATING = {"wf.prepare", "wf.fibres", "wf.field", "wf.mesh", "wf.flatten", "wf.assemble", "wf.render", "wf.resume"}
READ_ONLY = {
    "wf.inspect",
    "wf.status",
    "wf.doctor",
    "wf.plan",
    "wf.verify_tifxyz",
    "wf.prepared_verify",
    "wf.constant_sheet_status",
    "wf.sheet_atlas_query",
    "wf.sheet_atlas_verify",
    "wf.field_advice",
}
OPTIONAL = {
    "wf.models",
    "wf.export_sheets",
    "wf.export_uvw",
    "wf.tifxyz",
    "wf.extract_range",
    "wf.prepared_mesh",
    "wf.prepared_render",
    "wf.prepared_surfaces",
}
NEW_OR_RESUME = {
    # prepared ranges writes one file at --output and refuses an existing one.
    "wf.prepared_ranges",
    # export-spiral-crossings refuses an existing --output; the same command continues
    # its <output>.partial store.
    "wf.export_spiral_crossings",
    "wf.constant_sheet_prepare",
    "wf.constant_sheet_flatten",
    "wf.constant_sheet_import_native",
    "wf.constant_sheet_validate",
    "wf.constant_sheet_render",
    "wf.sheet_atlas_build",
    "wf.surface_export",
    "wf.surface_probe",
    "wf.surface_atlas",
    "wf.surface_geometry_check",
    "wf.ct_visuals",
    "wf.patch_visuals",
    "wf.run_watch",
    "wf.patch_continue",
    "wf.tifxyz_build",
}
STOPPABLE = {
    "wf.run",
    "wf.resume",
    *MUTATING,
    "wf.export_sheets",
    "wf.export_uvw",
    "wf.tifxyz",
    "wf.extract_range",
    "wf.constant_sheet_flatten",
    "wf.run_watch",
    "wf.prepared_mesh",
}
RECOVERY = {
    "wf.run": ("resume", "stop"),
    "wf.resume": ("resume", "stop"),
    "wf.prepare": ("resume",),
    "wf.fibres": ("resume",),
    "wf.field": ("resume",),
    "wf.mesh": ("resume",),
    "wf.flatten": ("resume",),
    "wf.assemble": ("resume",),
    "wf.render": ("resume",),
    "wf.prepared_build": ("prepared_resume",),
    "wf.prepared_mesh": ("prepared_resume",),
    "wf.prepared_render": ("prepared_resume",),
    "wf.prepared_surfaces": ("prepared_resume",),
    "wf.export_sheets": ("resume",),
    "wf.export_uvw": ("resume",),
    "wf.tifxyz": ("resume",),
    "wf.extract_range": ("resume",),
    "wf.constant_sheet_flatten": ("checkpoint", "import_native"),
}
SCREEN = {
    "wf.run": "New Run",
    "wf.plan": "New Run",
    "wf.status": "Jobs",
    "wf.resume": "Jobs",
    "wf.prepare": "Jobs",
    "wf.fibres": "Jobs",
    "wf.field": "Jobs",
    "wf.mesh": "Jobs",
    "wf.flatten": "Jobs",
    "wf.assemble": "Jobs",
    "wf.render": "Jobs",
    "wf.inspect": "Library",
    "wf.demo": "Experiments",
    "wf.export_sheets": "Surfaces / Atlas",
    "wf.export_uvw": "Surfaces / Atlas",
    "wf.export_spiral_crossings": "Surfaces / Atlas",
    "wf.extract_range": "Surfaces / Atlas",
    "wf.join_ranges": "Surfaces / Atlas",
    "wf.calibrate_spiral": "Plan",
    "wf.correct_field": "Plan",
    "wf.extract_spiral": "Plan",
    "wf.cut_range": "Plan",
    "wf.tifxyz": "Surfaces / Atlas",
    "wf.verify_tifxyz": "Surfaces / Atlas",
    "wf.surface_export": "Surfaces / Atlas",
    "wf.surface_probe": "Surfaces / Atlas",
    "wf.surface_atlas": "Surfaces / Atlas",
    "wf.surface_geometry_check": "Surfaces / Atlas",
    "wf.constant_sheet_prepare": "Surfaces / Atlas",
    "wf.constant_sheet_flatten": "Surfaces / Atlas",
    "wf.constant_sheet_import_native": "Surfaces / Atlas",
    "wf.constant_sheet_validate": "Surfaces / Atlas",
    "wf.constant_sheet_render": "Surfaces / Atlas",
    "wf.constant_sheet_status": "Surfaces / Atlas",
    "wf.sheet_atlas_build": "Surfaces / Atlas",
    "wf.sheet_atlas_query": "Surfaces / Atlas",
    "wf.sheet_atlas_verify": "Surfaces / Atlas",
    "wf.ct_visuals": "CT / Field Explorer",
    "wf.patch_visuals": "CT / Field Explorer",
    "wf.prepared_build": "New Run",
    "wf.prepared_resume": "Jobs",
    "wf.prepared_verify": "Jobs",
    "wf.prepared_mesh": "Jobs",
    "wf.prepared_render": "Jobs",
    "wf.prepared_surfaces": "Jobs",
    "wf.prepared_ranges": "Jobs",
    "wf.doctor": "Admin",
    "wf.models": "Admin",
    "wf.tifxyz_build": "Admin",
    "wf.run_watch": "Jobs",
    "wf.patch_continue": "Surfaces / Atlas",
}


class StudioAdapter(OperationAdapter):
    workspace_policy = "optional"

    def coverage(self) -> dict:
        from .recipes import RECIPES
        from .stages import ACTION_OPERATIONS, PENDING_CONTRACT, stage_hosts

        recipes = sorted(r.id for r in RECIPES.values() if r.operation_id == self.operation_id)
        status = "IMPLEMENTED"
        if recipes:
            endpoint = "/v1/projects/{id}/plans recipe " + " ".join(recipes)
            screen = SCREEN.get(self.operation_id, "Plan")
        elif hosts := stage_hosts(self.operation_id):
            endpoint = f"/v1/projects/{{id}}/runs/{{run_id}}/actions stage (on a {' or '.join(hosts)} run)"
            screen = "Run"
        elif self.operation_id in ACTION_OPERATIONS:
            endpoint = f"/v1/projects/{{id}}/runs/{{run_id}}/actions {ACTION_OPERATIONS[self.operation_id]}"
            screen = "Run"
        else:
            endpoint, screen, status = "", "", "PENDING"
        return {
            "operation_id": self.operation_id,
            "adapter": type(self).__name__,
            "endpoint": endpoint,
            "screen": screen,
            "tests": "tests/contract/test_adapters.py; tests/contract/test_cli_parity.py",
            "evidence": PENDING_CONTRACT.get(self.operation_id)
            or "frozen parser introspected; compile and preflight executed in tests",
            "implementation_status": status,
            "runtime_qualification": "UNQUALIFIED",
        }


def _build(operation: dict) -> StudioAdapter:
    adapter = StudioAdapter(operation)
    operation_id = operation["operation_id"]
    adapter.workspace_policy = (
        "new"
        if operation_id in NEW
        else "readonly"
        if operation_id in READ_ONLY
        else "existing"
        if operation_id in MUTATING
        else "new"
        if operation_id in NEW_OR_RESUME
        else "optional"
    )
    adapter.supports_stop = operation_id in STOPPABLE
    adapter.recovery_actions = RECOVERY.get(operation_id, ())
    return adapter


class Registry:
    def __init__(self) -> None:
        contract = load_contract()
        self.contract = contract
        self._adapters = {operation_id: _build(operation) for operation_id, operation in contract.operations.items()}

        for adapter in self._adapters.values():
            adapter.runtime_identity = contract.data.get("runtime_identity")

    def get(self, operation_id: str) -> StudioAdapter:
        try:
            return self._adapters[operation_id]
        except KeyError as error:
            raise KeyError(f"no adapter for {operation_id}") from error

    def adapters(self) -> list[StudioAdapter]:
        return [self._adapters[key] for key in sorted(self._adapters)]

    def operations(self) -> dict[str, dict]:
        return dict(self.contract.operations)

    def coverage_rows(self) -> list[dict]:
        rows = []
        for adapter in self.adapters():
            row = adapter.coverage()
            row["cli_path"] = " ".join(adapter.contract["invocation"]) or (adapter.contract.get("module") or "")
            row["classification"] = adapter.contract["classification"]
            rows.append(row)
        return rows


@lru_cache(maxsize=1)
def _registry() -> Registry:
    return Registry()


def registry() -> Registry:
    return _registry()


def get_adapter(operation_id: str) -> StudioAdapter:
    return registry().get(operation_id)
