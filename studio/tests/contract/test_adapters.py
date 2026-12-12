"""Every frozen operation gets a typed adapter that compiles a real argv."""

from __future__ import annotations

import pytest
from studio_adapters.base import Capabilities
from studio_adapters.generic import compile_parameters, validate_parameters
from studio_adapters.recipes import RECIPES, validate_recipe
from studio_adapters.registry import registry

CAPABILITIES = Capabilities(
    python_executable="/usr/bin/python3",
    cli_executable="/usr/bin/winding-field",
    cuda_available=False,
    managed_roots=[],
    runtime_profiles={"cpu": {"status": "QUALIFIED"}, "cuda": {"status": "UNQUALIFIED", "cuda": True}},
)


def sample_value(name: str, spec: dict):
    if spec.get("choices"):
        return spec["choices"][0]
    kind = spec.get("value_kind")
    if kind == "bool":
        return True
    if kind == "int":
        return 3
    if kind == "float":
        return 1.5
    if kind == "roi_zyx_half_open":
        return [0, 4, 0, 4, 0, 4]
    if kind == "float_list":
        return [1.0, 2.0]
    if kind == "list":
        return ["a", "b"]
    if kind == "path":
        return "$OUTPUT" if name in {"output", "run", "field_run"} else f"/tmp/{name}"
    return "value"


def full_request(adapter) -> dict:
    request = {}
    for name, spec in adapter.contract["parameters"].items():
        if name in {"action", "command"}:
            continue
        request[name] = sample_value(name, spec)
    return request


def test_registry_tracks_the_frozen_contract():
    contract = registry().contract
    adapters = registry().adapters()
    assert len(adapters) == len(contract.operations) == 55
    assert {adapter.operation_id for adapter in adapters} == set(contract.operations)


@pytest.mark.parametrize("adapter", registry().adapters(), ids=lambda adapter: adapter.operation_id)
def test_adapter_compiles_a_shell_free_argv(adapter):
    request = full_request(adapter)
    preflight = adapter.preflight(request, CAPABILITIES)
    assert preflight.ok or preflight.errors, "preflight must be a result, not an exception"
    compiled = compile_parameters(adapter, request, "test-namespace")
    argv = compiled.argv
    assert argv and all(isinstance(item, str) for item in argv)
    assert all("\x00" not in item and "\n" not in item for item in argv)
    assert compiled.parameter_digest == compile_parameters(adapter, request, "other").parameter_digest
    for positional in adapter.contract["positionals"]:
        if positional in {"action", "command"}:
            continue
        value = compiled.effective_parameters[positional]
        values = value if isinstance(value, (list, tuple)) else [value]
        for item in values:
            assert str(item) in argv


def test_unknown_and_mistyped_parameters_are_rejected():
    adapter = registry().get("wf.run")
    result = validate_parameters(adapter, {"not_a_flag": True})
    assert any(issue.code == "UNKNOWN_PARAMETER" for issue in result.errors)
    result = validate_parameters(adapter, {"roi": [1, 2, 3]})
    assert any(issue.code == "INVALID_ROI" for issue in result.errors)
    result = validate_parameters(adapter, {"stride": "3"})
    assert any(issue.code == "INVALID_TYPE" for issue in result.errors)


def test_missing_required_positional_does_not_silently_compile():
    adapter = registry().get("wf.assemble")
    with pytest.raises(ValueError, match="run"):
        compile_parameters(adapter, {}, "namespace")


def test_every_recipe_names_a_frozen_operation_and_validates_without_crashing():
    operations = set(registry().contract.operations)
    assert len(RECIPES) >= 40
    for recipe_id, recipe in RECIPES.items():
        assert recipe.operation_id in operations, recipe_id
        request = dict(recipe.defaults)
        result = validate_recipe(recipe, request, CAPABILITIES, {})
        assert isinstance(result.errors, list)


def test_prepared_field_recipe_validates_the_supplied_geometry():
    recipe = RECIPES["prepared.field.surfaces"]
    field = {
        "kind": "field_array",
        "shape_zyx": [4, 5, 6],
        "sha256": "a" * 64,
        "verification_scope": "FULL_TREE_SHA256",
    }
    parameters = {
        "output": "/tmp/out",
        "spacing_xyz": [2, 3, 4],
        "origin_xyz": [0, 0, 0],
        "levels": [-1, 0, 1],
    }
    merged = {**parameters, "field": "/tmp/field.npy"}
    assert validate_recipe(recipe, merged, CAPABILITIES, {"field": field}).ok

    missing = validate_recipe(recipe, parameters, CAPABILITIES, {})
    assert any(issue.code == "FIELD_REQUIRED" for issue in missing.errors)
    unhashed = validate_recipe(
        recipe, merged, CAPABILITIES, {"field": {**field, "verification_scope": "METADATA_ONLY"}}
    )
    assert any(issue.code == "FIELD_HASH" for issue in unhashed.errors)
    spacing = validate_recipe(recipe, {**merged, "spacing_xyz": [0, 1, 1]}, CAPABILITIES, {"field": field})
    assert any(issue.code == "FIELD_SPACING" for issue in spacing.errors)
    levels = validate_recipe(recipe, {**merged, "levels": [0, 0]}, CAPABILITIES, {"field": field})
    assert any(issue.code == "FIELD_LEVELS" for issue in levels.errors)


def test_cli_values_are_never_interpolated_into_a_shell_string():
    adapter = registry().get("wf.run")
    request = {"source": "/tmp/a b; rm -rf /$(whoami)", "output": "$OUTPUT"}
    compiled = compile_parameters(adapter, request, "namespace")
    assert "/tmp/a b; rm -rf /$(whoami)" in compiled.argv
    assert not any("sh -c" in item or "bash -c" in item for item in compiled.argv)


def test_boolean_optional_flags_are_booleans_and_state_the_requested_value():
    """BooleanOptionalAction flags (--x / --no-x) are booleans that pass the requested side."""
    run = registry().get("wf.run")
    spec = run.contract["parameters"]["previews"]
    assert spec["action"] == "booleanoptional" and spec["value_kind"] == "bool"
    request = full_request(run)
    assert validate_parameters(run, {**request, "previews": True}).errors == []
    assert any(
        issue.code == "INVALID_TYPE" for issue in validate_parameters(run, {**request, "previews": ["x"]}).errors
    )
    on = compile_parameters(run, {**request, "previews": True}, "namespace").argv
    off = compile_parameters(run, {**request, "previews": False}, "namespace").argv
    assert "--previews" in on and "--no-previews" not in on
    assert "--no-previews" in off and "--previews" not in off


def test_cli_2_always_writes_tifxyz():
    """CLI 2.0 removed --export-tifxyz/--no-export-tifxyz; no operation accepts them."""
    assert not [a.operation_id for a in registry().adapters() if "export_tifxyz" in a.contract["parameters"]]


def test_store_false_flags_are_passed_only_to_turn_the_option_off():
    """The contract spells argparse's store_false action as "storefalse"."""
    adapter, name, spec = next(
        (adapter, name, spec)
        for adapter in registry().adapters()
        for name, spec in adapter.contract["parameters"].items()
        if spec.get("action") == "storefalse" and name in adapter.contract["options"]
    )
    request = full_request(adapter)
    off = compile_parameters(adapter, {**request, name: False}, "namespace").argv
    on = compile_parameters(adapter, {**request, name: True}, "namespace").argv
    assert spec["flag"] in off and spec["flag"] not in on


def test_freeze_classifies_every_boolean_action_as_bool():
    from studio_contracts.freeze import _value_kind

    for action in ("storetrue", "storefalse", "booleanoptional"):
        assert _value_kind("anything", {"action": action, "nargs": 0}) == "bool"
    snapshot = registry().contract.data
    for operation in snapshot["operations"]:
        for name, spec in operation["parameters"].items():
            if spec.get("action") in {"storetrue", "storefalse", "booleanoptional"}:
                assert spec["value_kind"] == "bool", (operation["operation_id"], name)
