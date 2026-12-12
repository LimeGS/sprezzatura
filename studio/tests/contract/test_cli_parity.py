"""Every frozen CLI operation is reachable from Studio's UI, API and MCP.

UI, API and MCP share one route per operation: a recipe (plan form,
``POST /plans``, MCP ``create_plan``), a stage action of an existing run, or a
lifecycle action (``POST .../actions``, MCP ``run_action``).  A re-frozen contract
that adds an operation without one of these fails here.
"""

from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

from studio_adapters.recipes import RECIPES, recipe_payload
from studio_adapters.registry import registry
from studio_adapters.stages import (
    ACTION_OPERATIONS,
    FORBIDDEN_PARAMETERS,
    PENDING_CONTRACT,
    RUN_REFERENCES,
    STAGE_OPERATIONS,
)
from studio_contracts.snapshot import load_contract

ROOT = Path(__file__).resolve().parents[2]


def _routes() -> dict[str, str]:
    routes: dict[str, str] = {}
    for recipe in RECIPES.values():
        routes.setdefault(recipe.operation_id, "recipe")
    for stages in STAGE_OPERATIONS.values():
        for operation_id in stages:
            routes.setdefault(operation_id, "stage")
    for operation_id in ACTION_OPERATIONS:
        routes.setdefault(operation_id, "action")
    return routes


def test_every_operation_has_a_studio_route():
    operations = set(load_contract().operations)
    routes = _routes()
    missing = sorted(operations - set(routes) - set(PENDING_CONTRACT))
    assert missing == [], f"CLI operations with no Studio recipe, stage or action: {missing}"
    assert set(routes) <= operations, "a route names an operation the contract does not have"


def test_pending_operations_are_only_those_whose_parser_is_not_frozen():
    # When a re-freeze captures their parser, this fails until they get a route.
    contract = load_contract()
    for operation_id in PENDING_CONTRACT:
        assert operation_id not in _routes()
        parameters = contract.operation(operation_id)["parameters"]
        assert set(parameters) <= {"_cli_config"}, f"{operation_id} parser is now frozen; give it a route"


def test_stage_and_reference_tables_match_the_contract():
    contract = load_contract()
    for host, stages in STAGE_OPERATIONS.items():
        assert host in contract.operations
        for operation_id, positional in stages.items():
            assert positional in contract.operation(operation_id)["positionals"]
    for consumer, parameters in RUN_REFERENCES.items():
        assert any(r.operation_id == consumer for r in RECIPES.values()), consumer
        for name, producers in parameters.items():
            assert name in contract.operation(consumer)["parameters"]
            assert all(p in contract.operations for p in producers)


def test_recipes_expose_every_client_settable_flag():
    for recipe in RECIPES.values():
        operation = load_contract().operation(recipe.operation_id)
        exposed = set(recipe_payload(recipe)["parameters"]["properties"])
        assert set(operation["parameters"]) == exposed, recipe.id
        assert not set(recipe.defaults) & FORBIDDEN_PARAMETERS


def test_coverage_matrix_is_generated_from_the_routes():
    sys.path.insert(0, str(ROOT / "packages" / "contracts"))
    from studio_contracts import freeze

    operations = [load_contract().operation(k) for k in load_contract().operations]
    original = freeze.STUDIO_ROOT
    buffer = io.StringIO()

    class _Path:
        def open(self, *args, **kwargs):
            class _Ctx:
                def __enter__(self_inner):
                    return buffer

                def __exit__(self_inner, *exc):
                    return False

            return _Ctx()

    class _Root:
        def __truediv__(self, name):
            return _Path()

    try:
        freeze.STUDIO_ROOT = _Root()
        freeze.write_coverage(operations)
    finally:
        freeze.STUDIO_ROOT = original
    expected = list(csv.DictReader(io.StringIO(buffer.getvalue())))
    with (ROOT / "coverage-matrix.csv").open() as stream:
        saved = list(csv.DictReader(stream))
    assert saved == expected, "coverage-matrix.csv is stale; regenerate it with freeze.write_coverage"
    rows = {row["operation_id"]: row for row in registry().coverage_rows()}
    for operation_id, row in rows.items():
        if operation_id in PENDING_CONTRACT:
            assert row["implementation_status"] == "PENDING"
        else:
            assert row["implementation_status"] == "IMPLEMENTED" and row["endpoint"], operation_id
