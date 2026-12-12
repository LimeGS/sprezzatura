"""Check frozen Studio B and optionally compare a provisional local CLI parser."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIGEST = "9f5a85aaf3e335aae13337be22d8dcdb9d0ef01e063eb6df59d949ffe6a53706"
IMAGE = "ghcr.io/limegs/winding-field-cli@sha256:33ccc352c238a7e64f750c4365b2c35bfcbd6888fffe6aa972457fa20a863110"
CLI = "165449df28ba5a492abaa04837c1f3d93838c15c"
CORE = "793c2891ba11cb73a58124cc8fc2864018381dae"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def index(rows):
    by_id = {row["operation_id"]: row for row in rows}
    require(len(by_id) == len(rows), "duplicate operation ID")
    return by_id


def historical(studio):
    def load(name):
        return json.loads((studio / name).read_text())

    snapshot = load("cli-contract.snapshot.json")
    inventory = load("workflow-inventory.json")
    runtime = load("runtime-capabilities.json")
    with (studio / "coverage-matrix.csv").open(newline="") as stream:
        coverage = index(list(csv.DictReader(stream)))
    env = dict(
        line.split("=", 1)
        for line in (studio / "deploy/cli-image.env").read_text().splitlines()
        if line.startswith("CLI_")
    )
    capture = snapshot["capture"]
    normalized = {
        "schema": snapshot["schema"],
        "operations": snapshot["operations"],
        **{
            k: capture[k]
            for k in ("parsers", "entrypoint_errors", "cli_module_version")
        },
    }
    canonical = json.dumps(
        normalized, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    require(
        hashlib.sha256(canonical.encode()).hexdigest()
        == snapshot["contract_digest"]
        == DIGEST,
        "B digest mismatch",
    )
    require(
        inventory["cli_commit"]
        == snapshot["cli"]["git"]["commit"]
        == env["CLI_SOURCE_COMMIT"]
        == CLI,
        "CLI mismatch",
    )
    require(
        snapshot["core"]["pinned_revision"]
        == snapshot["core"]["git"]["commit"]
        == CORE,
        "core mismatch",
    )
    require(snapshot["runtime"] == runtime, "capabilities mismatch")
    require(
        inventory["cli_worktree_identity"] == snapshot["cli"]["git"]["identity_sha256"],
        "worktree mismatch",
    )
    for key in ("external_tools", "declared_but_absent"):
        require(inventory[key] == runtime[key], "tool inventory mismatch")
    require(
        snapshot["cli"]["image"]
        == capture["image"]
        == runtime["cli"]["image"]
        == IMAGE
        == env["CLI_REPOSITORY"] + "@" + env["CLI_DIGEST"],
        "image mismatch",
    )
    require(
        capture["cli_module_version"]
        == env["CLI_VERSION"]
        == env["CLI_TAG"]
        == "2.0.3",
        "version mismatch",
    )
    ops = index(snapshot["operations"])
    require(
        len(capture["parsers"]["root"]["subcommands"])
        == snapshot["counts"]["root_commands"]
        == 35,
        "root count",
    )
    require(
        len(ops) == snapshot["counts"]["public_operations"] == 55, "operation count"
    )
    require(ops == index(inventory["operations"]), "inventory mismatch")
    require(coverage.keys() == ops.keys(), "coverage mismatch")
    for key, spec in ops.items():
        row = coverage[key]
        require(
            row["cli_path"] == invocation(spec)
            and row["classification"] == spec["classification"],
            key,
        )
        require(
            row["runtime_qualification"] == "UNQUALIFIED",
            "historical runtime status changed",
        )
    return snapshot, coverage


def invocation(op):
    return " ".join(op["invocation"]) or op["module"]


# This process never writes a contract. Verify import origins before accepting any parser.
PROBE = """
import json, sys, contextlib, io
from pathlib import Path
roots = [Path(arg) for arg in sys.argv[1:]]
sys.path[:0] = [str(p) for p in roots]
from studio_contracts import introspect, freeze
with contextlib.redirect_stdout(io.StringIO()) as buffer:
    introspect.main()
import winding_field, dataset_config
for root, module in zip(roots, (introspect, winding_field, dataset_config), strict=True):
    if not Path(module.__file__).resolve().is_relative_to(root):
        raise ValueError(f"unexpected module origin: {module.__file__}")
raw = json.loads(buffer.getvalue())
if raw["errors"]:
    raise ValueError(raw["errors"])
parsers = raw["captures"]
defaults = freeze.normalize_host_defaults(parsers)
capture = {"parsers": parsers, "cli_module_version": raw["version"], "entrypoint_errors": {}}
ops = freeze.build_operations(capture)
print(json.dumps({"roots": sorted(parsers["root"]["subcommands"]), "operations": ops,
    "digest": freeze.contract_digest(freeze.normalized_contract(ops, capture)),
    "version": raw["version"], "host_defaults": defaults}, allow_nan=False))
"""


def host_capture(studio, cli, core):
    paths = [studio / "packages/contracts", cli / "src", core / "src"]
    with tempfile.TemporaryDirectory() as tmp:
        probe = subprocess.run(
            [
                sys.executable,
                "-B",
                "-P",
                "-c",
                PROBE,
                *(p.resolve(strict=True) for p in paths),
            ],
            cwd=tmp,
            capture_output=True,
            text=True,
            check=False,
        )
    require(probe.returncode == 0, "host introspection failed: " + probe.stderr[-3000:])
    return json.loads(probe.stdout)


def different_keys(left, right):
    return sorted(
        key
        for key in left.keys() | right.keys()
        if key not in left or key not in right or left[key] != right[key]
    )


def matrix(snapshot, coverage, host):
    old, new = index(snapshot["operations"]), index(host["operations"])
    report = io.StringIO()
    writer = csv.writer(report, lineterminator="\n")
    writer.writerow(
        [
            "operation_id",
            "B_path",
            "B_role",
            "B_runtime",
            "host_path",
            "host_delta",
            "added_parameters",
            "removed_parameters",
            "changed_parameters",
            "changed_fields",
            "C_contract",
            "C_UI_API_MCP",
            "C_execution",
            "C_science",
            "host_digest",
        ]
    )
    for key in sorted(old.keys() | new.keys()):
        a, b = old.get(key, {}), new.get(key, {})
        delta = (
            "added"
            if not a
            else "removed"
            if not b
            else "unchanged"
            if a == b
            else "changed"
        )
        left, right = a.get("parameters", {}), b.get("parameters", {})
        changes = []
        for name in sorted(left.keys() & right.keys()):
            before, after = left[name], right[name]
            attrs = different_keys(before, after)
            if attrs:
                changes.append(f"{name}({','.join(attrs)})")
        fields = [k for k in different_keys(a, b) if k != "parameters"]
        writer.writerow(
            [
                key,
                invocation(a) if a else "",
                a.get("classification", ""),
                coverage.get(key, {}).get("runtime_qualification", ""),
                invocation(b) if b else "",
                delta,
                " ".join(sorted(right.keys() - left.keys())),
                " ".join(sorted(left.keys() - right.keys())),
                " ".join(changes),
                " ".join(fields),
                *(["NOT_RUN"] * 4),
                host["digest"],
            ]
        )
    return report.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studio", type=Path, default=ROOT / "studio")
    parser.add_argument("--cli", type=Path, default=ROOT / "components/cli")
    parser.add_argument("--core", type=Path, default=ROOT / "components/core")
    parser.add_argument(
        "--host", action="store_true", help="also check provisional host matrix"
    )
    parser.add_argument(
        "--output", type=Path, help="write new provisional matrix instead of comparing"
    )
    args = parser.parse_args()
    if args.output and not args.host:
        parser.error("--output requires --host")
    snapshot, coverage = historical(args.studio)
    result = {
        "B_digest": DIGEST,
        "B_operations": len(coverage),
        "B_runtime": "UNQUALIFIED",
    }
    if args.host:
        host = host_capture(args.studio, args.cli, args.core)
        csv_data = matrix(snapshot, coverage, host)
        if args.output:
            with args.output.open("x", newline="") as handle:
                handle.write(csv_data)
        else:
            require(
                csv_data == (ROOT / "docs/migration/compatibility.csv").read_text(),
                "host matrix drift",
            )
        result.update(
            host_digest=host["digest"],
            host_version=host["version"],
            host_roots=len(host["roots"]),
            host_operations=len(host["operations"]),
            host_status="INCONCLUSIVE",
            image_check="NOT_RUN",
        )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
