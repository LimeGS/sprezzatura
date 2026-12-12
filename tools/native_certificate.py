"""Check a fixed native PCG and Schwarz witness using the installed Lean verifier."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import field_certification
import numpy as np

# Independent integer specification and prepared input for a nonzero exterior
# anchor and three disjoint updates. No candidate matrix or residual is trusted.
SPEC = {
    "shape_zyx": [1, 1, 4],
    "anchors": [[0, 2]],
    "observations": [
        {"terms": [[0, -1], [j, 1]], "weight": 1, "target": j} for j in (1, 2, 3)
    ],
}
ROWS = b"""WFROWS1 1 1 4 1 3
0 2
1 1 2 0 -1 1 1
1 2 2 0 -1 2 1
1 3 2 0 -1 3 1
"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def decode(folder, tag):
    pointer = (folder / "CURRENT").read_text()
    require(re.fullmatch("[0-9a-f]{64}", pointer), "invalid generation")
    raw = (folder / pointer).read_bytes()
    require(digest(raw) == pointer, "checkpoint hash mismatch")
    lines = raw.decode("ascii").splitlines()
    require(len(lines) == 4, "incomplete checkpoint")
    require(lines[0] == f"{tag} {digest(ROWS)} 1", "wrong solver, objective or sweep")
    values = np.asarray([float(n) for n in lines[1].split()], dtype=np.float64)
    require(values.size == 4 and np.isfinite(values).all(), "invalid support")
    return pointer, values.reshape(SPEC["shape_zyx"])


def check(binary, root, script):
    spec = root / "spec.json"
    req = root / "request.json"
    problem = root / "input.rows"
    field = root / "field.npy"
    problem.write_bytes(ROWS)
    spec.write_text(json.dumps(SPEC, sort_keys=True))
    spec_hash = digest(spec.read_bytes())
    req.write_text(
        json.dumps(
            {"version": 1, "property": "exact_minimum", "spec_sha256": spec_hash}
        )
    )
    request_hash = digest(req.read_bytes())
    cases = []
    for tag, args in (
        ("WFPCG1", []),
        (
            "WFSCHWARZ2 1 2",
            ["--block-size", "1", "--coarse-factor", "2", "--spill-rows"],
        ),
        ("WFSCHWARZ1 1", ["--block-size", "1", "--workers", "4", "--spill-rows"]),
    ):
        folder = root / tag
        subprocess.run(
            [binary, *args, "solve", problem, folder, "1"],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        require(problem.read_bytes() == ROWS, "prepared input changed")
        generation, values = decode(folder, tag)
        for tamper in (False, True):
            sample = values.copy()
            if tamper:
                sample[0, 0, 3] += 1
            np.save(field, sample, allow_pickle=False)
            field_hash = digest(field.read_bytes())
            command = [
                sys.executable,
                script,
                spec,
                field,
                "--request",
                req,
                "--request-sha256",
                request_hash,
                "--block-nodes",
                "1",
            ]
            result = subprocess.run(command, cwd=root, capture_output=True, check=False)
            require(result.stdout, result.stderr.decode())
            receipt = json.loads(result.stdout)
            require(result.returncode == int(tamper), "unexpected verifier exit")
            require(receipt["certified"] is (not tamper), "wrong proof verdict")
            require(receipt["property"] == "exact_minimum", "wrong property")
            require(
                receipt["spec_sha256"] == spec_hash
                and receipt["request_sha256"] == request_hash,
                "objective or request mismatch",
            )
            require(receipt["field_sha256"] == field_hash, "decoded field mismatch")
            if not tamper:
                require(
                    receipt["owner_count"] == 4 and receipt["block_nodes"] == 1,
                    "incomplete owners",
                )
            cases.append(
                {
                    "solver": tag,
                    "checkpoint_sha256": generation,
                    "tampered": tamper,
                    "receipt": receipt,
                }
            )
    return {
        "status": "PASS",
        "binary_sha256": digest(binary.read_bytes()),
        "input_sha256": digest(ROWS),
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    exe = parser.parse_args().binary.resolve(strict=True)
    require(
        Path(field_certification.__file__)
        .resolve()
        .is_relative_to(Path(sys.prefix).resolve()),
        "use the installed core verifier",
    )
    with (
        tempfile.TemporaryDirectory() as workspace,
        field_certification.verifier_script() as checker,
    ):
        print(json.dumps(check(exe, Path(workspace), checker), sort_keys=True))
