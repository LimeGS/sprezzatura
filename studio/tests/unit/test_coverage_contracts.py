"""Direct unit tests for shared coverage constants and box algebra in studio_contracts.coverage."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest
from studio_api.services import coverage as api_coverage
from studio_api.services import public_ct
from studio_contracts import coverage as contract_coverage
from studio_science import geometry


def test_constants_and_reexports():
    assert contract_coverage.PUBLIC_ROOT == "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
    assert contract_coverage.MAX_REGIONS == 128

    assert api_coverage.PUBLIC_ROOT == contract_coverage.PUBLIC_ROOT
    assert public_ct.PUBLIC_ROOT == contract_coverage.PUBLIC_ROOT
    assert geometry.PUBLIC_ROOT == contract_coverage.PUBLIC_ROOT
    assert geometry.MAX_REGIONS == contract_coverage.MAX_REGIONS
    assert not hasattr(api_coverage, "MAX_REGIONS")

    assert api_coverage._coverage_error is contract_coverage.coverage_error
    assert api_coverage._require is contract_coverage.require
    assert api_coverage._intersection is contract_coverage.intersection
    assert api_coverage.merge_regions is contract_coverage.merge_regions

    assert geometry._coverage_error is contract_coverage.coverage_error
    assert geometry._require is contract_coverage.require
    assert geometry._intersection is contract_coverage.intersection
    assert geometry.merge_regions is contract_coverage.merge_regions


def test_coverage_contracts_uses_stdlib_only():
    source = Path(contract_coverage.__file__).read_text()
    tree = ast.parse(source)
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    assert imports <= sys.stdlib_module_names


def test_coverage_error_formats_value_error_and_generic_error():
    assert contract_coverage.coverage_error(ValueError("bad grid"), "lasagna_input") == {
        "code": "COVERAGE_UNKNOWN",
        "message": "bad grid",
        "field_path": "lasagna_input",
    }
    assert contract_coverage.coverage_error(RuntimeError("boom"), "source") == {
        "code": "COVERAGE_UNKNOWN",
        "message": "Cannot resolve input coverage; check acquisition metadata and CT availability.",
        "field_path": "source",
    }


def test_require_passes_or_raises_value_error():
    assert contract_coverage.require(True, "should not raise") is None
    with pytest.raises(ValueError, match="missing metadata"):
        contract_coverage.require(False, "missing metadata")


def test_intersection_overlap_touching_and_disjoint():
    a = [0, 10, 0, 20, 0, 30]
    assert contract_coverage.intersection(a, a) == [0, 10, 0, 20, 0, 30]
    assert contract_coverage.intersection(a, [5, 15, 10, 25, 20, 40]) == [5, 10, 10, 20, 20, 30]
    # Touching faces have empty half-open intersection.
    assert contract_coverage.intersection(a, [10, 20, 0, 20, 0, 30]) is None
    assert contract_coverage.intersection(a, [0, 10, 20, 40, 0, 30]) is None
    assert contract_coverage.intersection(a, [0, 10, 0, 20, 30, 60]) is None
    # Disjoint boxes.
    assert contract_coverage.intersection(a, [12, 20, 0, 20, 0, 30]) is None


def test_merge_regions_deduplicates_merges_axes_and_preserves_gaps():
    assert contract_coverage.merge_regions([]) == []
    # Deduplication.
    assert contract_coverage.merge_regions([[0, 5, 0, 5, 0, 5], [0, 5, 0, 5, 0, 5]]) == [[0, 5, 0, 5, 0, 5]]
    # Adjacent along Z, Y, and X axes.
    assert contract_coverage.merge_regions([[0, 10, 0, 20, 0, 30], [10, 20, 0, 20, 0, 30]]) == [[0, 20, 0, 20, 0, 30]]
    assert contract_coverage.merge_regions([[0, 10, 0, 10, 0, 30], [0, 10, 10, 20, 0, 30]]) == [[0, 10, 0, 20, 0, 30]]
    assert contract_coverage.merge_regions([[0, 10, 0, 20, 0, 15], [0, 10, 0, 20, 15, 30]]) == [[0, 10, 0, 20, 0, 30]]
    # Overlapping along an axis.
    assert contract_coverage.merge_regions([[0, 12, 0, 20, 0, 30], [8, 20, 0, 20, 0, 30]]) == [[0, 20, 0, 20, 0, 30]]
    # Transitive 2D/3D merge: four quadrants merge into one box.
    quadrants = [
        [0, 10, 0, 10, 0, 5],
        [10, 20, 0, 10, 0, 5],
        [0, 10, 10, 20, 0, 5],
        [10, 20, 10, 20, 0, 5],
    ]
    assert contract_coverage.merge_regions(quadrants) == [[0, 20, 0, 20, 0, 5]]
    # Non-bridging gap stays separate.
    assert contract_coverage.merge_regions([[0, 10, 0, 20, 0, 20], [11, 20, 0, 20, 0, 20]]) == [
        [0, 10, 0, 20, 0, 20],
        [11, 20, 0, 20, 0, 20],
    ]
