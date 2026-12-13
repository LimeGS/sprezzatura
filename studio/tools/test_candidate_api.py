"""Exercise Studio routing using an isolated parser capture from a local CLI wheel."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from studio_contracts import freeze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli-python", type=Path, required=True)
    parser.add_argument("--host-matrix", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    program = freeze.introspection_program(str(root / "packages/contracts"))
    with tempfile.TemporaryDirectory() as directory:
        raw = json.loads(subprocess.check_output([args.cli_python.absolute(), "-I", "-c", program], cwd=directory))
        if raw["errors"]:
            raise ValueError(raw["errors"])
        freeze.normalize_host_defaults(raw["captures"])
        capture = {"cli_module_version": raw["version"], "parsers": raw["captures"], "entrypoint_errors": raw["errors"]}
        operations = freeze.build_operations(capture)
        contract = Path(directory) / "test-only.json"
        digest = freeze.contract_digest(freeze.normalized_contract(operations, capture))
        if args.host_matrix:
            freeze.check_host_matrix(args.host_matrix, operations, digest)
        freeze.write_json(
            contract,
            {
                "schema": freeze.SCHEMA,
                "contract_digest": digest,
                "capture": capture,
                "operations": operations,
                "scope": "host contract test only",
            },
        )
        print(
            json.dumps(
                {
                    "host_parser": digest,
                    "operations": len(operations),
                    "version": raw["version"],
                    "module": raw["modules"]["winding_field"],
                }
            ),
            flush=True,
        )
        env = os.environ | {
            "STUDIO_CONTRACT_PATH": str(contract),
            "WINDING_FIELD_CLI_PYTHON": str(args.cli_python.absolute()),
        }
        subprocess.run(
            [sys.executable, "-m", "pytest", "-ra", "tests/integration/candidate_contract.py"],
            env=env,
            cwd=root,
            check=True,
        )


if __name__ == "__main__":
    main()
