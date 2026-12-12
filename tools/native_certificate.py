"""Check native PCG, AMG and Schwarz witnesses using the installed Lean verifier."""

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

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
    vectors = [tuple(map(float, line.split())) for line in lines[1:]]
    for vector in vectors:
        require(
            len(vector) == math.prod(SPEC["shape_zyx"])
            and all(map(math.isfinite, vector)),
            "invalid support",
        )
    return pointer, vectors[0]


def _load(data):
    def unique(pairs):
        result = dict(pairs)
        require(len(pairs) == len(result), "duplicate certificate field")
        return result

    return json.loads(data, object_pairs_hook=unique)


def _canonical(data):
    return json.dumps(data, sort_keys=True, allow_nan=False)


def check_bundle(path, receipt):
    """Bind every owner range and proof to the exact bytes in a published bundle."""
    with ZipFile(path) as bundle:
        require(
            len(set(bundle.namelist())) == len(bundle.namelist()),
            "duplicate certificate member",
        )
        require(
            _canonical(_load(bundle.read("receipt.json"))) == _canonical(receipt),
            "published receipt mismatch",
        )
        for name, key in (
            ("field.npy", "field_sha256"),
            ("request.json", "request_sha256"),
            ("problem.json", "spec_sha256"),
            ("FieldModel.lean", "model_sha256"),
            ("GlobalMinimum.lean", "composition_sha256"),
            ("owners.jsonl", "proof_sha256"),
        ):
            require(
                digest(bundle.read(name)) == receipt[key], f"published {name} mismatch"
            )
        owners = [_load(line) for line in bundle.read("owners.jsonl").splitlines()]
        count = math.prod(SPEC["shape_zyx"])
        require(
            type(receipt["owner_count"]) is int
            and type(receipt["block_nodes"]) is int
            and len(owners) == receipt["owner_count"] == count
            and receipt["block_nodes"] == 1,
            "incomplete owners",
        )
        for index, owner in enumerate(owners):
            proof = f"owners/Owner{index:016d}.lean"
            require(
                isinstance(owner, dict)
                and type(owner.get("lo")) is int
                and type(owner.get("hi")) is int
                and owner
                == {
                    "lo": index,
                    "hi": index + 1,
                    "proof": proof,
                    "sha256": digest(bundle.read(proof)),
                },
                "wrong owner partition or proof",
            )


def reject_invalid(command, root, bundle, diagnostic):
    result = subprocess.run(command, cwd=root, capture_output=True, check=False)
    require(
        result.returncode == 1
        and not result.stdout
        and result.stderr.decode().strip().endswith("ValueError: " + diagnostic),
        f"expected rejection for {diagnostic}",
    )
    require(not bundle.exists(), "invalid proof was published")


def check_inputs(root, command, field, sample, bundle):
    """Exercise the installed verifier before Lean with two invalid inputs."""
    import numpy as np

    other = root / "other.json"
    other.write_text(json.dumps(SPEC | {"anchors": [[0, 3]]}, sort_keys=True))
    mismatch = "problem digest differs from the independent request"
    reject_invalid([*command[:2], other, *command[3:]], root, bundle, mismatch)
    incomplete = "owner proofs require the complete declared ZYX volume"
    np.save(field, sample[:, :, :-1], allow_pickle=False)
    reject_invalid(command, root, bundle, incomplete)
    return {"wrong_objective": mismatch, "incomplete_support": incomplete}


def check(binary, root, script):
    import numpy as np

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
    rejected = {}
    binary_hash = digest(binary.read_bytes())
    for tag, args in (
        ("WFPCG1", []),
        ("WFAMG1", ["--amg"]),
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
        generation, vector = decode(folder, tag)
        values = np.asarray(vector, dtype=np.float64).reshape(SPEC["shape_zyx"])
        require(vector == (2.0, 3.0, 4.0, 5.0), "unexpected exact solution")
        for tamper in (False, True):
            sample = values.copy()
            if tamper:
                sample[0, 0, 3] += 1
            np.save(field, sample, allow_pickle=False)
            field_hash = digest(field.read_bytes())
            bundle = folder / ("tamper.zip" if tamper else "verified.zip")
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
                "--publish",
                bundle,
            ]
            if not rejected:
                rejected = check_inputs(root, command, field, sample, bundle)
                np.save(field, sample, allow_pickle=False)
            result = subprocess.run(command, cwd=root, capture_output=True, check=False)
            require(result.stdout, result.stderr.decode())
            receipt = _load(result.stdout)
            require(result.returncode == int(tamper), "unexpected verifier exit")
            require(receipt["certified"] is (not tamper), "wrong proof verdict")
            require(receipt["property"] == "exact_minimum", "wrong property")
            require(
                receipt["spec_sha256"] == spec_hash
                and receipt["request_sha256"] == request_hash,
                "objective or request mismatch",
            )
            require(receipt["field_sha256"] == field_hash, "decoded field mismatch")
            if tamper:
                require(not bundle.exists(), "perturbed field published")
                require(
                    receipt.get("failed_owner") == [3, 4]
                    and "checkOwner" in receipt.get("kernel_diagnostic", "")
                    and "is false" in receipt["kernel_diagnostic"],
                    "missing owner counterexample",
                )
            else:
                check_bundle(bundle, receipt)
            cases.append(
                {
                    "solver": tag,
                    "checkpoint_sha256": generation,
                    "tampered": tamper,
                    "receipt": receipt,
                }
            )
    require(digest(binary.read_bytes()) == binary_hash, "native executable changed")
    return {
        "status": "PASS",
        "rejected_inputs": rejected,
        "binary_sha256": binary_hash,
        "input_sha256": digest(ROWS),
        "cases": cases,
    }


if __name__ == "__main__":
    import field_certification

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
