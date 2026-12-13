"""Check native PCG, AMG and Schwarz witnesses using the installed Lean verifier."""

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
from fractions import Fraction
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


# The two free nodes are in separate owners. The final row observes their
# sum relative to an external anchor. At the optimum, three nonzero misfits
# cancel in the free normal equations, with total weighted energy 24.
COUPLED_SPEC = {
    "shape_zyx": [1, 1, 3],
    "anchors": [[0, 1]],
    "observations": [
        {"terms": [[1, 1]], "weight": 1, "target": -2},
        {"terms": [[1, 1]], "weight": 3, "target": 2},
        {"terms": [[2, 1]], "weight": 4, "target": -2},
        {"terms": [[0, -2], [1, 1], [2, 1]], "weight": 4, "target": 0},
    ],
}
COUPLED_ROWS = b"""WFROWS1 1 1 3 1 4
0 1
1 -2 1 1 1
3 2 1 1 1
4 -2 1 2 1
4 0 3 0 -2 1 1 2 1
"""

# AMG accepts scalar rows and differences, not the three-term observation
# above. Two contradictory measurements leave a nonzero minimum. The last
# edge joins separate proof owners and separate Schwarz blocks.
EDGE_SPEC = {
    "shape_zyx": [1, 1, 3],
    "anchors": [[0, 1]],
    "observations": [
        {"terms": [[0, -1], [1, 1]], "weight": 1, "target": 0},
        {"terms": [[0, -1], [1, 1]], "weight": 1, "target": 2},
        {"terms": [[1, -1], [2, 1]], "weight": 2, "target": -2},
    ],
}
EDGE_ROWS = b"""WFROWS1 1 1 3 1 3
0 1
1 0 2 0 -1 1 1
1 2 2 0 -1 1 1
2 -2 2 1 -1 2 1
"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def decode(folder, tag, *, rows=ROWS, count=4, cursor=1):
    pointer = (folder / "CURRENT").read_text()
    require(re.fullmatch("[0-9a-f]{64}", pointer), "invalid generation")
    raw = (folder / pointer).read_bytes()
    require(digest(raw) == pointer, "checkpoint hash mismatch")
    lines = raw.decode("ascii").splitlines()
    require(len(lines) == 4, "incomplete checkpoint")
    require(
        lines[0] == f"{tag} {digest(rows)} {cursor}", "wrong solver, objective or sweep"
    )
    vectors = [tuple(map(float, line.split())) for line in lines[1:]]
    for line, vector in zip(lines[1:], vectors, strict=True):
        require(
            len(vector) == count and all(map(math.isfinite, vector)), "invalid support"
        )
        # Python float also accepts e.g. "+2", "1_0" and "1e-9999".
        # A native generation re-encodes the binary64 bits with setprecision(17).
        require(
            line.split() == [format(x, ".17g") for x in vector],
            "noncanonical checkpoint value",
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


def check_bundle(path, receipt, *, count=4, block_nodes=1):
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
        starts = range(0, count, block_nodes)
        require(
            type(receipt["owner_count"]) is int
            and type(receipt["block_nodes"]) is int
            and len(owners) == receipt["owner_count"] == len(starts)
            and receipt["block_nodes"] == block_nodes,
            "incomplete owners",
        )
        require(
            {name for name in bundle.namelist() if name.startswith("owners/")}
            == {f"owners/Owner{start:016d}.lean" for start in starts},
            "unlisted or missing owner proof",
        )
        for index, owner in zip(starts, owners, strict=True):
            proof = f"owners/Owner{index:016d}.lean"
            require(
                isinstance(owner, dict)
                and type(owner.get("lo")) is int
                and type(owner.get("hi")) is int
                and owner
                == {
                    "lo": index,
                    "hi": min(index + block_nodes, count),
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
    """Exercise the installed verifier before passing valid inputs to Lean."""
    import numpy as np

    other = root / "other.json"
    model = _load(command[2].read_bytes())
    other.write_text(json.dumps(model | {"anchors": [[0, 3]]}, sort_keys=True))
    mismatch = "problem digest differs from the independent request"
    reject_invalid([*command[:2], other, *command[3:]], root, bundle, mismatch)
    stale = "verification request digest differs"
    mismatched = command.copy()
    mismatched[command.index("--request-sha256") + 1] = "0" * 64
    reject_invalid(mismatched, root, bundle, stale)
    incomplete = "owner proofs require the complete declared ZYX volume"
    np.save(field, sample[:, :, :-1], allow_pickle=False)
    reject_invalid(command, root, bundle, incomplete)
    return {
        "wrong_objective": mismatch,
        "incomplete_support": incomplete,
        "stale_request": stale,
    }


def check_input_rows(model, rows):
    """Match every integer observation and hard anchor before solving either fixture."""
    anchors = model["anchors"]
    observations = model["observations"]
    records = [[*model["shape_zyx"], len(anchors), len(observations)], *anchors]
    for row in observations:
        terms = row["terms"]
        records.append(
            [
                row["weight"],
                row["target"],
                len(terms),
                *(v for pair in terms for v in pair),
            ]
        )
    expected = "WFROWS1 " + "".join(
        " ".join(map(str, record)) + "\n" for record in records
    )
    require(
        expected.encode("ascii") == rows,
        "prepared rows differ from proof specification",
    )


def exact_metrics(model, vector):
    """Recompute the weighted energy and free residual squared in rational arithmetic."""
    require(len(vector) == math.prod(model["shape_zyx"]), "incomplete model support")
    values = list(map(Fraction, vector))
    fixed = dict(model["anchors"])
    require(all(values[i] == value for i, value in fixed.items()), "wrong hard anchor")
    energy = 0
    residual = [0] * len(values)
    for row in model["observations"]:
        error = row["target"] - sum(values[i] * c for i, c in row["terms"])
        energy += row["weight"] * error**2
        for i, c in row["terms"]:
            if i not in fixed:
                residual[i] += c * row["weight"] * error
    return energy, sum(r**2 for r in residual)


def recover(binary, problem, folder, tag, args, model, rows, steps):
    """Compare committed states against the exact model and an uninterrupted solve."""
    event = "SweepCommitted" if tag.startswith("WFSCHWARZ") else "IterationCommitted"
    count = math.prod(model["shape_zyx"])
    generations = []
    for op, (cursor, expected) in zip(("solve", "resume-to"), steps, strict=True):
        command = [binary, *args, "--events", op, problem, folder, str(cursor)]
        result = subprocess.run(command, capture_output=True, check=True)
        generation, vector = decode(folder, tag, rows=rows, count=count, cursor=cursor)
        require(vector == expected, "unexpected recovered field")
        if cursor == 0:
            require(not result.stderr, "initial state emitted a commit notification")
        else:
            require(
                _canonical(_load(result.stderr))
                == _canonical(
                    {
                        "event": event,
                        "iterations": cursor,
                        "generation_sha256": generation,
                        "problem_sha256": digest(rows),
                    }
                ),
                "commit notification mismatch",
            )
        report = _load(result.stdout)
        energy, residual_sq = exact_metrics(model, vector)
        require(
            report["field"] == list(vector)
            and report["problem_sha256"] == digest(rows)
            and report["iterations"] == cursor
            and report["energy"] == energy
            and report["residual_norm"] == math.sqrt(residual_sq)
            and report["converged"] is (residual_sq == 0),
            "recovery disagrees with exact observation model",
        )
        generations.append(generation)

    # A consumer can lose the final acknowledgement and repeat its target.
    replay = subprocess.run(command, capture_output=True, check=True)
    require(
        not replay.stderr and replay.stdout == result.stdout,
        "repeated target changed the report or emitted a second event",
    )
    uninterrupted = folder.with_name(folder.name + "-uninterrupted")
    subprocess.run(
        [binary, *args, "solve", problem, uninterrupted, str(cursor)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    require(
        decode(uninterrupted, tag, rows=rows, count=count, cursor=cursor)[0]
        == generations[-1],
        "restart generation differs",
    )
    return generations


def check_fixture(binary, root, script, *, fixture):
    import numpy as np

    schwarz = [
        (
            "WFSCHWARZ2 1 2",
            ["--block-size", "1", "--coarse-factor", "2", "--spill-rows"],
        ),
        ("WFSCHWARZ1 1", ["--block-size", "1", "--workers", "4", "--spill-rows"]),
    ]
    if fixture == "coupled":
        model, rows, block_nodes = COUPLED_SPEC, COUPLED_ROWS, 2
        solvers = [("WFPCG1", [])]
        steps = ((1, (1, 1.5, 0)), (2, (1, 2, -1)))
    elif fixture == "edges":
        model, rows, block_nodes = EDGE_SPEC, EDGE_ROWS, 2
        solvers = [("WFAMG1", ["--amg"]), *schwarz]
        steps = ((0, (1, 0, 0)), (1, (1, 2, 0)))
    elif fixture == "anchored":
        model, rows, block_nodes = SPEC, ROWS, 1
        solvers = [("WFPCG1", []), ("WFAMG1", ["--amg"]), *schwarz]
        steps = ((0, (2, 0, 0, 0)), (1, (2, 3, 4, 5)))
    else:
        raise ValueError("unrecognized proof fixture")
    cases = []
    rejected = {}
    check_input_rows(model, rows)
    root.mkdir()
    spec = root / "spec.json"
    req = root / "request.json"
    problem = root / "input.rows"
    field = root / "field.npy"
    problem.write_bytes(rows)
    spec.write_text(json.dumps(model, sort_keys=True))
    spec_hash = digest(spec.read_bytes())
    req.write_text(
        json.dumps(
            {"version": 1, "property": "exact_minimum", "spec_sha256": spec_hash}
        )
    )
    request_hash = digest(req.read_bytes())
    for tag, args in solvers:
        folder = root / tag
        generations = []
        if fixture != "anchored" or tag.startswith("WFSCHWARZ"):
            generations = recover(
                binary, problem, folder, tag, args, model, rows, steps
            )
            generation, vector = decode(
                folder,
                tag,
                rows=rows,
                count=math.prod(model["shape_zyx"]),
                cursor=steps[-1][0],
            )
            require(generation == generations[-1], "recovered checkpoint changed")
        else:
            subprocess.run(
                [binary, *args, "solve", problem, folder, "1"],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            generation, vector = decode(folder, tag)
            require(vector == (2.0, 3.0, 4.0, 5.0), "unexpected exact solution")
        require(problem.read_bytes() == rows, "prepared input changed")
        values = np.asarray(vector, dtype=np.float64).reshape(model["shape_zyx"])
        for tamper in (False, True):
            sample = values.copy()
            if tamper:
                sample[0, 0, -1] += 1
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
                str(block_nodes),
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
                    receipt.get("failed_owner")
                    == ([3, 4] if fixture == "anchored" else [0, 2])
                    and "checkOwner" in receipt.get("kernel_diagnostic", "")
                    and "is false" in receipt["kernel_diagnostic"],
                    "missing owner counterexample",
                )
            else:
                check_bundle(
                    bundle, receipt, count=values.size, block_nodes=block_nodes
                )
            cases.append(
                {
                    "solver": tag,
                    **({"generations": generations} if generations else {}),
                    "checkpoint_sha256": generation,
                    "tampered": tamper,
                    "receipt": receipt,
                }
            )
    return {
        "rejected_inputs": rejected,
        "input_sha256": digest(rows),
        "cases": cases,
    }


def check(binary, root, script):
    binary_hash = digest(binary.read_bytes())
    baseline = check_fixture(binary, root / "anchored", script, fixture="anchored")
    recovered = check_fixture(binary, root / "coupled", script, fixture="coupled")
    edges = check_fixture(binary, root / "edges", script, fixture="edges")
    require(digest(binary.read_bytes()) == binary_hash, "native executable changed")
    return {
        "status": "PASS",
        "binary_sha256": binary_hash,
        **baseline,
        "coupled_recovery": recovered,
        "edge_recovery": edges,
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
