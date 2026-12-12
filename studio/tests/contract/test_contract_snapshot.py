"""Gate 0 artifacts are frozen evidence; drift must be visible."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from studio_contracts.snapshot import load_contract

ROOT = Path(__file__).resolve().parents[2]


def test_contract_digest_and_counts_are_stable():
    contract = load_contract()
    assert contract.digest == "9f5a85aaf3e335aae13337be22d8dcdb9d0ef01e063eb6df59d949ffe6a53706"
    assert len(contract.operations) == 55
    snapshot = json.loads((ROOT / "cli-contract.snapshot.json").read_text())
    assert snapshot["counts"]["root_commands"] == 35
    assert snapshot["counts"]["public_operations"] == 55
    assert snapshot["contract_digest"] == contract.digest
    assert snapshot["inventory_reconciliation"]["reference_public_actions"] == 43
    inventory = json.loads((ROOT / "workflow-inventory.json").read_text())
    assert len(inventory["operations"]) == 55


def test_snapshot_reports_reference_tools_by_presence_not_by_guess():
    """A reference tool is either present (and listed with its digest) or declared absent, never both."""
    snapshot = json.loads((ROOT / "cli-contract.snapshot.json").read_text())
    absent = {entry["path"] for entry in snapshot["runtime"]["declared_but_absent"]}
    present = {entry["path"]: entry for entry in snapshot["runtime"]["external_tools"]}
    assert not absent & set(present)
    assert "tools/bench_solver.py" in absent | set(present)
    assert all(not entry["exposed"] for path, entry in present.items() if path.startswith("tools/bench_"))


def test_runtime_capabilities_never_claim_unavailable_accelerators():
    capabilities = json.loads((ROOT / "runtime-capabilities.json").read_text())
    cuda = capabilities["accelerators"]["cuda"]
    assert cuda["available"] is False
    assert cuda["qualified"] is False


def test_coverage_matrix_has_a_row_per_operation_and_no_pending_rows():
    with (ROOT / "coverage-matrix.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 55
    assert {row["operation_id"] for row in rows} == set(load_contract().operations)
    from studio_adapters.stages import PENDING_CONTRACT

    pending = {row["operation_id"] for row in rows if row["implementation_status"] == "PENDING"}
    assert pending == set(PENDING_CONTRACT)
    assert all(row["tests"] for row in rows)


def test_frozen_contract_digest_matches_the_artifact():
    snapshot = json.loads((ROOT / "cli-contract.snapshot.json").read_text())
    normalized = {
        "schema": snapshot["contract"]["schema"] if "contract" in snapshot else snapshot["schema"],
        "operations": snapshot["operations"],
        "parsers": snapshot["capture"]["parsers"],
        "entrypoint_errors": snapshot["capture"]["entrypoint_errors"],
        "cli_module_version": snapshot["capture"]["cli_module_version"],
    }
    canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == snapshot["contract_digest"]


def test_host_dependent_defaults_are_left_to_the_job_host():
    """scroll merge --workers defaults to half the CPUs of whichever machine builds the
    parser; the snapshot leaves it unset so the digest does not depend on the freeze host."""
    snapshot = json.loads((ROOT / "cli-contract.snapshot.json").read_text())
    assert snapshot["capture"]["host_dependent_defaults"] == [
        {
            "capture": "scroll",
            "path": ["merge"],
            "dest": "workers",
            "rule": "max(1, os.cpu_count() // 2) (winding_field.scroll)",
        }
    ]
    assert load_contract().operations["wf.scroll_merge"]["parameters"]["workers"]["default"] is None
