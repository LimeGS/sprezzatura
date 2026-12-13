"""Check native PCG, AMG and Schwarz witnesses using the installed Lean verifier."""

import argparse
import hashlib
import json
import math
import re
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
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


# A second, independent route to the proof model starts with gridded input.
# The checker receives the arrays, geometry and fibre, never this row table.
# ZYX strides are 4, 2 and 1. The centre sample interpolates all eight corners.
GRID_SPEC = {
    "shape_zyx": [2, 2, 2],
    "anchors": [[i, 1] for i in range(7)],
    "observations": [
        {"terms": [[i, -1], [j, 1]], "weight": 2, "target": target}
        for i, j, target in (
            (0, 4, 3),
            (0, 2, 2),
            (0, 1, 1),
            (1, 5, 3),
            (1, 3, 2),
            (2, 6, 3),
            (2, 3, 1),
            (3, 7, 3),
            (4, 6, 2),
            (4, 5, 1),
            (5, 7, 2),
            (6, 7, 1),
        )
    ]
    + [{"terms": [[i, 0.125] for i in range(8)], "weight": 64, "target": 1.25}],
}


def grid_spec(root: Path) -> dict:
    """Freeze original IEEE operands separately from the prepared solver rows."""
    import numpy as np

    def operand(name, array):
        path = root / name
        np.save(path, array, allow_pickle=False)
        return {"path": name, "sha256": digest(path.read_bytes())}

    origin = [10, 20, 30]
    target = np.full((2, 2, 2, 3), 0.5, dtype=np.float32)
    weights = np.array([[[1, 3], [3, 1]], [[3, 1], [1, 3]]], dtype=np.float64)
    # Only the field nodes on dark exterior samples are anchored. CT has
    # twice the spatial resolution, with a light far corner and interstices.
    ct = np.full((3, 3, 3), 5, dtype=np.uint16)
    ct[::2, ::2, ::2] = 0
    ct[-1, -1, -1] = 5
    return {
        "shape_zyx": [2, 2, 2],
        "grid": {
            "origin_xyz": origin,
            "spacing_xyz": [2, 4, 6],
            "target": operand("target.npy", target),
            "weights": operand("weights.npy", weights),
            "fibres": [{"to_xyz": [11, 22, 33], "target": "5/4", "weight": 64}],
            "ct": {
                "origin_xyz": origin,
                "spacing_xyz": [1, 2, 3],
                "volume": operand("ct.npy", ct),
                "black": 0,
                "exterior_faces": ["x_min", "x_max"],
                "anchor": 1,
            },
        },
    }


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

    def finite(token):
        value = float(token)
        require(math.isfinite(value), "nonfinite certificate field")
        return value

    return json.loads(
        data, object_pairs_hook=unique, parse_constant=finite, parse_float=finite
    )


def _canonical(data):
    return json.dumps(data, sort_keys=True, allow_nan=False)


def check_model(raw: bytes, model: dict, vector: tuple) -> None:
    """Compare concrete Lean declarations with the rows and decoded witness.

    Our fixtures have integral fields, anchors and weights. The grid fibre
    introduces dyadic targets and coefficients, cleared by one common scale.
    """
    rows = model["observations"]
    scale = math.lcm(
        *(
            Fraction(x).denominator
            for row in rows
            for x in [row["target"], *(c for _, c in row["terms"])]
        )
    )
    encoded = []
    for row in rows:
        terms = ", ".join(f"({i}, {int(Fraction(c) * scale)})" for i, c in row["terms"])
        target = int(Fraction(row["target"]) * scale)
        encoded.append(f"⟨{row['weight']}, [{terms}], {target}⟩")
    fixed = dict(model["anchors"])
    values = []
    require(len(vector) == math.prod(model["shape_zyx"]), "incomplete model support")
    for i, value in enumerate(vector):
        require(value == int(value), "expected integral final witness")
        anchor = f"some ({fixed[i]})" if i in fixed else "none"
        values.append(f"({int(value)}, {anchor})")
    require(
        [line for line in raw.decode().splitlines() if line.startswith("def ")]
        == [
            f"def nodeCount : Nat := {len(vector)}",
            f"def rows : List SparseRow := [{', '.join(encoded)}]",
            f"def values : FieldValues := (.leaf [{', '.join(values)}])",
            "def free (i : Nat) := (values.entry i).2.isNone",
            "def anchors : QField := ⟨fun i => (values.entry i).2.getD 0, 1, by decide⟩",
            "def x : QField := ⟨fun i => (values.entry i).1, 1, by decide⟩",
        ],
        "Lean model differs from prepared observations or decoded witness",
    )


def check_bundle(path, receipt, *, count=4, block_nodes=1, model=None, vector=None):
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
        members = (
            ("field.npy", "field_sha256"),
            ("request.json", "request_sha256"),
            ("problem.json", "spec_sha256"),
            ("FieldModel.lean", "model_sha256"),
            ("GlobalMinimum.lean", "composition_sha256"),
            ("owners.jsonl", "proof_sha256"),
        )
        for name, key in members:
            require(
                digest(bundle.read(name)) == receipt[key], f"published {name} mismatch"
            )
        if model is not None:
            check_model(bundle.read("FieldModel.lean"), model, vector)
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
            set(bundle.namelist())
            == {
                "receipt.json",
                *(name for name, _ in members),
                *(f"owners/Owner{start:016d}.lean" for start in starts),
            },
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
    operands = {
        name: f"evidence hash mismatch: {name}"
        for name in ("input.rows", "native.json")
    }
    if any(item["path"] == "initial.wfseed" for item in model["sources"]):
        operands["initial.wfseed"] = "evidence hash mismatch: initial.wfseed"
    if "grid" in model:
        grid = model["grid"]
        for source in (grid["target"], grid["weights"], grid["ct"]["volume"]):
            name = source["path"]
            operands[name] = f"grid operand digest differs: {name}"
    np.save(field, sample, allow_pickle=False)
    for name, diagnostic in operands.items():
        path = root / name
        original = path.read_bytes()
        try:
            path.write_bytes(original + b"\0")
            reject_invalid(command, root, bundle, diagnostic)
        finally:
            path.write_bytes(original)
    return {
        "changed_operands": operands,
        "wrong_objective": mismatch,
        "incomplete_support": incomplete,
        "stale_request": stale,
    }


def encode_rows(model: dict) -> bytes:
    """Render every independently specified observation and hard anchor."""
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
    return expected.encode("ascii")


def check_input_rows(model, rows):
    require(
        encode_rows(model) == rows,
        "prepared rows differ from proof specification",
    )


def normal_equations(model: dict, vector: tuple) -> tuple:
    """Exact energy, projected free residual and Jacobi diagonal from input rows."""
    require(len(vector) == math.prod(model["shape_zyx"]), "incomplete model support")
    values = list(map(Fraction, vector))
    fixed = dict(model["anchors"])
    require(all(values[i] == value for i, value in fixed.items()), "wrong hard anchor")
    energy = Fraction(0)
    residual = [Fraction(0)] * len(values)
    diagonal = [Fraction(0)] * len(values)
    for row in model["observations"]:
        terms = [(i, Fraction(c)) for i, c in row["terms"]]
        weight = Fraction(row["weight"])
        error = Fraction(row["target"]) - sum(values[i] * c for i, c in terms)
        energy += weight * error**2
        for i, c in terms:
            if i not in fixed:
                residual[i] += c * weight * error
                diagonal[i] += c * weight * c
    return energy, residual, diagonal


def exact_metrics(model, vector):
    energy, residual, _ = normal_equations(model, vector)
    return energy, sum(r**2 for r in residual)


def exact_token(value: float | Fraction) -> str:
    """Every stored scalar in these trajectories is exactly representable."""
    require(Fraction(float(value)) == value, "inexact reference vector")
    return format(float(value), ".17g")


@dataclass(frozen=True)
class State:
    payload: bytes
    report: dict

    @property
    def generation(self) -> str:
        return digest(self.payload)

    @property
    def event(self) -> dict:
        sweep = self.report["method"] == "multiplicative-schwarz"
        return {
            "event": "SweepCommitted" if sweep else "IterationCommitted",
            "iterations": self.report["iterations"],
            "generation_sha256": self.generation,
            "problem_sha256": self.report["problem_sha256"],
        }


def expected_states(
    tag: str, model: dict, rows: bytes, fields: tuple, *, seeded: bool = False
) -> list[State]:
    """Derive all three vectors independently, including paused PCG directions."""
    check_input_rows(model, rows)
    fixed = dict(model["anchors"])
    n = math.prod(model["shape_zyx"])
    cold = tuple(fixed.get(i, 0) for i in range(n))
    require((fields[0] != cold) == seeded, "wrong initial field")
    # Even an imported correction uses the problem's original norm scale.
    scale = math.sqrt(exact_metrics(model, cold)[1]) or 1
    schwarz = {"method": "multiplicative-schwarz", "block_size": 1, "blocks": n}
    methods = {
        "WFPCG1": {"method": "jacobi-pcg"},
        "WFAMG1": {"method": "amg-pcg", "amg_levels": 1},
        "WFSCHWARZ1 1": schwarz,
        "WFSCHWARZ2 1 2": schwarz | {"coarse_factor": 2},
    }
    states = []
    previous_rz = Fraction(0)
    direction = []
    for cursor, field in enumerate(fields):
        energy, residual, diagonal = normal_equations(model, field)
        norm = math.sqrt(sum(r**2 for r in residual))
        require((norm == 0) == (cursor == len(fields) - 1), "unexpected stationarity")
        z = [
            r / d if d else Fraction(0) for r, d in zip(residual, diagonal, strict=True)
        ]
        rz = sum(r * a for r, a in zip(residual, z, strict=True))
        if tag == "WFAMG1":
            # Both grounded test graphs fit the direct coarse solve. Its
            # correction is the stationary field minus the initial field.
            require(len(fields) == 2, "expected one coarse correction")
            direction = [
                Fraction(x - y) for x, y in zip(fields[1], fields[0], strict=True)
            ]
        elif tag == "WFPCG1" and cursor:
            # Check the full update, including off-diagonal couplings.
            curvature = sum(
                row["weight"]
                * sum(Fraction(c) * direction[i] for i, c in row["terms"]) ** 2
                for row in model["observations"]
            )
            alpha = previous_rz / curvature
            require(
                all(
                    Fraction(x) + alpha * p == y
                    for x, p, y in zip(
                        fields[cursor - 1], direction, field, strict=True
                    )
                ),
                "wrong PCG step",
            )
            # Converged PCG retains the direction used for the last step.
            if norm:
                direction = [
                    a + (rz / previous_rz) * p
                    for a, p in zip(z, direction, strict=True)
                ]
        else:
            direction = z
        previous_rz = rz
        vectors = [field, residual, direction]
        raw = f"{tag} {digest(rows)} {cursor}\n" + "".join(
            " ".join(map(exact_token, vector)) + " \n" for vector in vectors
        )
        # Match the executable's integer spelling for integral real values.
        report = {
            "backend": "cpu",
            "precision": "float64",
            **methods[tag],
            "problem_sha256": digest(rows),
            "nodes": n,
            "rows": len(model["observations"]),
            "rtol": 1e-12,
            "iterations": cursor,
            "residual_norm": int(norm) if norm.is_integer() else norm,
            "relative_residual": int(norm / scale)
            if (norm / scale).is_integer()
            else norm / scale,
            "energy": _load(exact_token(energy)),
            "converged": norm == 0,
            "reason": "converged" if norm == 0 else "maxiter",
            "physical_review": "unassessed",
            "field": list(field),
        }
        states.append(State(raw.encode("ascii"), report))
    return states


def check_journal(folder: Path, states: list[State]) -> None:
    """Bind CURRENT and every immutable generation, including the initial state."""
    expected = {s.generation: s.payload for s in states}
    expected["CURRENT"] = states[-1].generation.encode("ascii")
    require(
        not folder.is_symlink() and {p.name for p in folder.iterdir()} == set(expected),
        "unexpected checkpoint journal",
    )
    for name, payload in expected.items():
        path = folder / name
        require(
            not path.is_symlink()
            and path.is_file()
            and path.stat().st_size == len(payload)
            and path.read_bytes() == payload,
            "checkpoint state mismatch",
        )


def check_result(
    result: subprocess.CompletedProcess, report: dict, events: list, status: int = 0
) -> None:
    require(result.returncode == status, f"unexpected native exit {result.returncode}")
    require(
        _canonical(_load(result.stdout)) == _canonical(report),
        "native receipt differs from exact reference",
    )
    actual = [_load(line) for line in result.stderr.splitlines()]
    require(_canonical(actual) == _canonical(events), "commit notification mismatch")


def recover(
    binary: Path,
    problem: Path,
    folder: Path,
    args: list,
    model: dict,
    rows: bytes,
    states: list[State],
    seed: Path | None,
) -> list[dict]:
    """Audit fresh readers, absolute and relative resumes, and uninterrupted replay."""

    def run(*command):
        return subprocess.run(
            [binary, *args, *command], capture_output=True, check=False
        )

    def initialize(destination):
        if seed is not None:
            return run("seed", problem, destination, seed)
        return run("--events", "solve", problem, destination, "0")

    def rejected(source, cursor, message):
        result = run("--events", "resume-to", source, folder, str(cursor))
        require(
            result.returncode == 1
            and not result.stdout
            and result.stderr == (message + "\n").encode(),
            "invalid resume was not rejected",
        )

    history = []
    for cursor, state in enumerate(states):
        result = (
            run("--events", "resume-to", problem, folder, str(cursor))
            if cursor
            else initialize(folder)
        )
        events = [state.event] if cursor else []
        check_result(result, state.report, events)
        check_journal(folder, states[: cursor + 1])
        snapshot = state.report | {"generation_sha256": state.generation}
        check_result(run("snapshot", problem, folder), snapshot, [])
        check_journal(folder, states[: cursor + 1])
        check_result(
            run("verify", problem, folder),
            state.report,
            [],
            0 if state.report["converged"] else 2,
        )
        check_journal(folder, states[: cursor + 1])
        replay = run("--events", "resume-to", problem, folder, str(cursor))
        check_result(replay, state.report, [])
        require(replay.stdout == result.stdout, "repeated target changed the report")
        check_journal(folder, states[: cursor + 1])
        history.append(
            {
                "generation_sha256": state.generation,
                "report": _load(result.stdout),
                "events": events,
            }
        )

    # A valid problem with the same support but a different observation must
    # never advance the original journal. A rewind is also an error.
    changed = folder.with_name(folder.name + "-changed.rows")
    first, *rest = model["observations"]
    changed.write_bytes(
        encode_rows(
            model | {"observations": [first | {"target": first["target"] + 1}, *rest]}
        )
    )
    rejected(changed, cursor + 1, "incompatible checkpoint")
    check_journal(folder, states)
    rejected(problem, cursor - 1, "target precedes committed cursor")
    check_journal(folder, states)
    # A read-only event sink fails *after* the first durable commit. Even
    # without an acknowledgement, snapshot must see that state, and retry
    # must finish without replaying a notification for the committed step.
    lost = folder.with_name(folder.name + "-lost")
    start = "solve"
    if seed is not None:
        check_result(initialize(lost), states[0].report, [])
        start = "resume-to"
    with problem.open("rb") as sink:
        failed = subprocess.run(
            [binary, *args, "--events", start, problem, lost, str(cursor)],
            stdout=subprocess.PIPE,
            stderr=sink,
            check=False,
        )
    require(failed.returncode == 1 and not failed.stdout, "event sink failure ignored")
    check_journal(lost, states[:2])
    check_result(
        run("snapshot", problem, lost),
        states[1].report | {"generation_sha256": states[1].generation},
        [],
    )
    check_journal(lost, states[:2])
    check_result(
        run("--events", "resume-to", problem, lost, str(cursor)),
        state.report,
        [s.event for s in states[2:]],
    )
    check_journal(lost, states)
    for mode in (start, "resume"):
        other = folder.with_name(folder.name + "-" + mode)
        if mode != "solve":
            check_result(initialize(other), states[0].report, [])
            check_journal(other, states[:1])
        if mode == "resume":
            (other / ".stage").write_bytes(b"incomplete transaction")
        result = run("--events", mode, problem, other, str(cursor))
        check_result(result, state.report, [s.event for s in states[1:]])
        check_journal(other, states)
    require(problem.read_bytes() == rows, "prepared input changed")
    return history


@dataclass(frozen=True)
class Fixture:
    model: dict
    rows: bytes
    block_nodes: int
    solvers: tuple
    fields: tuple
    failed_owner: tuple[int, int]
    seeded: bool = False


def fixtures() -> dict[str, Fixture]:
    schwarz = (
        (
            "WFSCHWARZ2 1 2",
            ["--block-size", "1", "--coarse-factor", "2", "--spill-rows"],
        ),
        ("WFSCHWARZ1 1", ["--block-size", "1", "--workers", "4", "--spill-rows"]),
    )
    pcg = ("WFPCG1", [])
    amg = ("WFAMG1", ["--amg"])
    return {
        "anchored": Fixture(
            SPEC, ROWS, 1, (pcg, amg, *schwarz), ((2, 0, 0, 0), (2, 3, 4, 5)), (3, 4)
        ),
        "coupled": Fixture(
            COUPLED_SPEC,
            COUPLED_ROWS,
            2,
            (pcg,),
            ((1, 0, 0), (1, 1.5, 0), (1, 2, -1)),
            (0, 2),
        ),
        "edges": Fixture(
            EDGE_SPEC, EDGE_ROWS, 2, (amg, *schwarz), ((1, 0, 0), (1, 2, 0)), (0, 2)
        ),
        "grid": Fixture(
            GRID_SPEC,
            encode_rows(GRID_SPEC),
            4,
            (("WFPCG1", ["--spill-rows"]),),
            ((1,) * 7 + (0,), (1,) * 7 + (3,)),
            (4, 8),
        ),
        "seeded": Fixture(
            GRID_SPEC,
            encode_rows(GRID_SPEC),
            4,
            (("WFPCG1", ["--spill-rows"]),),
            ((1,) * 7 + (2,), (1,) * 7 + (3,)),
            (4, 8),
            seeded=True,
        ),
    }


def proof_sources(rows: bytes, references: dict[str, list[State]]) -> list[dict]:
    """Pin canonical rows, native reports and every journal member before solving."""
    reports = {}
    sources = [{"path": "input.rows", "sha256": digest(rows)}]
    for tag, states in references.items():
        reports[tag] = [
            {
                "generation_sha256": state.generation,
                "report": state.report,
                "events": [state.event] if i else [],
            }
            for i, state in enumerate(states)
        ]
        for state in states:
            sources.append(
                {"path": f"{tag}/{state.generation}", "sha256": state.generation}
            )
        sources.append(
            {"path": f"{tag}/CURRENT", "sha256": digest(states[-1].generation.encode())}
        )
    sources.append(
        {"path": "native.json", "sha256": digest(_canonical(reports).encode())}
    )
    return sources


def check_sources(root: Path, objective: dict) -> None:
    sources = list(objective["sources"])
    if "grid" in objective:
        grid = objective["grid"]
        sources.extend((grid["target"], grid["weights"], grid["ct"]["volume"]))
    for entry in sources:
        path = root / entry["path"]
        require(
            not path.is_symlink()
            and path.is_file()
            and digest(path.read_bytes()) == entry["sha256"],
            f"pinned proof source changed: {entry['path']}",
        )


def prepare_witness(binary: Path, root: Path, fixture: str) -> dict:
    """Prepare and replay the native witness. This step alone confers no certificate."""
    test = fixtures()[fixture]
    model, rows = test.model, test.rows
    root.mkdir()
    spec = root / "spec.json"
    req = root / "request.json"
    problem = root / "input.rows"
    problem.write_bytes(rows)
    objective = grid_spec(root) if fixture in ("grid", "seeded") else model
    references = {
        tag: expected_states(tag, model, rows, test.fields, seeded=test.seeded)
        for tag, _ in test.solvers
    }
    sources = proof_sources(rows, references)
    seed = None
    if test.seeded:
        seed = root / "initial.wfseed"
        initial = test.fields[0]
        raw = f"WFSEED1 {digest(rows)}\n".encode("ascii") + struct.pack(
            f"<{len(initial)}d", *initial
        )
        sources.append({"path": seed.name, "sha256": digest(raw)})
        seed.write_bytes(raw)
    objective = objective | {"sources": sources}
    spec.write_text(_canonical(objective))
    spec_hash = digest(spec.read_bytes())
    req.write_text(
        json.dumps(
            {"version": 1, "property": "exact_minimum", "spec_sha256": spec_hash}
        )
    )
    request_hash = digest(req.read_bytes())
    recovery = {
        tag: recover(
            binary, problem, root / tag, args, model, rows, references[tag], seed
        )
        for tag, args in test.solvers
    }
    (root / "native.json").write_text(_canonical(recovery))
    check_sources(root, objective)
    return {
        "recovery": recovery,
        **({"grid": objective["grid"]} if "grid" in objective else {}),
        **({"seed_sha256": digest(seed.read_bytes())} if seed else {}),
        "input_sha256": digest(rows),
        "spec_sha256": spec_hash,
        "request_sha256": request_hash,
    }


def check_fixture(binary: Path, root: Path, script: Path, *, fixture: str) -> dict:
    import numpy as np

    test = fixtures()[fixture]
    model, rows, block_nodes = test.model, test.rows, test.block_nodes
    cases = []
    rejected = {}
    witness = prepare_witness(binary, root, fixture)
    spec = root / "spec.json"
    req = root / "request.json"
    field = root / "field.npy"
    spec_hash = witness["spec_sha256"]
    request_hash = witness["request_sha256"]
    for tag, history in witness["recovery"].items():
        folder = root / tag
        generations = [entry["generation_sha256"] for entry in history]
        generation, vector = decode(
            folder,
            tag,
            rows=rows,
            count=math.prod(model["shape_zyx"]),
            cursor=len(test.fields) - 1,
        )
        require(
            generation == generations[-1] and vector == test.fields[-1],
            "recovered checkpoint changed",
        )
        values = np.asarray(vector, dtype=np.float64).reshape(model["shape_zyx"])
        for tamper in (False, True):
            sample = values.copy()
            if tamper:
                sample.flat[-1] += 1
            np.save(field, sample, allow_pickle=False)
            field_hash = digest(field.read_bytes())
            bundle = root / (tag + ("-tamper.zip" if tamper else "-verified.zip"))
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
            require(
                receipt["certified"] is (not tamper)
                and receipt["verdict"] == ("inconclusive" if tamper else "certified")
                and receipt["energy_budget"] is None
                and receipt["field_budget_raw"] is None,
                "wrong proof verdict",
            )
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
                    _canonical(receipt.get("failed_owner"))
                    == _canonical(test.failed_owner)
                    and "checkOwner" in receipt.get("kernel_diagnostic", "")
                    and "is false" in receipt["kernel_diagnostic"],
                    "missing owner counterexample",
                )
            else:
                check_bundle(
                    bundle,
                    receipt,
                    count=values.size,
                    block_nodes=block_nodes,
                    model=model,
                    vector=vector,
                )
            cases.append(
                {
                    "solver": tag,
                    "generations": generations,
                    "checkpoint_sha256": generation,
                    "tampered": tamper,
                    "receipt": receipt,
                }
            )
        check_journal(
            folder, expected_states(tag, model, rows, test.fields, seeded=test.seeded)
        )
    objective = spec.read_bytes()
    require(
        digest(objective) == spec_hash and digest(req.read_bytes()) == request_hash,
        "witness inputs changed",
    )
    check_sources(root, _load(objective))
    return {
        **witness,
        "rejected_inputs": rejected,
        "cases": cases,
    }


def check(binary, root, script):
    binary_hash = digest(binary.read_bytes())
    baseline = check_fixture(binary, root / "anchored", script, fixture="anchored")
    recovered = check_fixture(binary, root / "coupled", script, fixture="coupled")
    edges = check_fixture(binary, root / "edges", script, fixture="edges")
    grid = check_fixture(binary, root / "grid", script, fixture="grid")
    seeded = check_fixture(binary, root / "seeded", script, fixture="seeded")
    cold, warm = (case["recovery"]["WFPCG1"][-1] for case in (grid, seeded))
    require(
        _canonical(cold["report"]) == _canonical(warm["report"])
        and cold["generation_sha256"] != warm["generation_sha256"],
        "seed must preserve the solution while retaining its own PCG direction",
    )
    require(digest(binary.read_bytes()) == binary_hash, "native executable changed")
    return {
        "status": "PASS",
        "binary_sha256": binary_hash,
        **baseline,
        "coupled_recovery": recovered,
        "edge_recovery": edges,
        "grid_recovery": grid,
        "seed_recovery": seeded,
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
