"""Compare standalone fibre assembly, archive identity and a CPU solve with installed Core."""

import hashlib
import io
import json
import os
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from common import arclength, iter_fibre_records, load_fibers
from constraint_templates import StencilConstraints
from field_constraints import (
    QuadraticConstraints,
    combine_constraints,
    consensus_constraints,
    pair_constraints,
    sample_matrix,
)
from field_solver import solve_field
from physical_grid import check_pair_resolution
from winding_field import long_pairs
from winding_field.field_pairs import spline_pairs, spline_samples
from winding_field.long_pairs import chain_pairs
from winding_field.splines import supported_pieces
from winding_surface_observations import concat_stencil_constraints

SHAPE = (4, 5, 7)
ORIGIN = np.array([10.0, -2.0, 4.0])
SPACING = np.array([1.0, 2.0, 0.5])
UPPER = ORIGIN + (np.array(SHAPE[::-1]) - 1) * SPACING
GRID = ORIGIN, SPACING, SHAPE
CURVES = {
    7: np.array([[10.0, 0, 5], [12.5625, 0, 5], [12.75, 3.5, 4.5], [15.75, 6, 5.5]]),
    # Cross a 256-segment block boundary. Preserve the repeated endpoint once.
    9007199254740993: np.column_stack(
        [np.arange(261) / 64 + 10, np.ones(261), np.full(261, 4.5)]
    ),
}


def historical_pairs():
    """Use the actual CLI samplers on the same supported physical polylines."""
    short, long = [], []
    pitch = float(SPACING.min())
    for points in CURVES.values():
        a, b = spline_pairs(points, ORIGIN, UPPER, pitch)
        samples = list(spline_samples(points, ORIGIN, UPPER, pitch))
        np.testing.assert_array_equal(a, np.concatenate([s[:-1] for s in samples]))
        np.testing.assert_array_equal(b, np.concatenate([s[1:] for s in samples]))
        short.append((a, b, np.full(len(a), 2.0)))
        for lag in (1.0, 2.25):
            a, b = chain_pairs(points, lag)
            keep = np.linalg.norm(b - a, axis=1) >= pitch
            long.append((a[keep], b[keep], np.full(keep.sum(), 0.75)))
    return tuple(np.concatenate(arrays) for arrays in zip(*short, *long, strict=True))


def check_afv(archive: Path) -> None:
    bounds = {"x0": 0, "x1": 7, "y0": 0, "y1": 5, "z0": 0, "z1": 4}
    records = list(iter_fibre_records(archive))
    curves = load_fibers(archive, bounds)
    for record, (fid, points), (expected_id, expected) in zip(
        records, curves, CURVES.items(), strict=True
    ):
        np.testing.assert_equal([record["fibre_id"], fid], [expected_id, expected_id])
        np.testing.assert_array_equal(points, record["points_xyz"])
        np.testing.assert_array_equal(ORIGIN + points * SPACING, expected)


def prepare_splines(root: Path) -> None:
    """Build real CLI postings from SQLite curves that span a block boundary."""
    spline = np.random.default_rng(42).uniform(-1, 5, (300, 3))
    spline[:5] = [[-1, 1, 0.75], [-1, 1, 0.75], [3, 1, 0.75], [3, -2, 0], [4, -1, 1]]
    trace = np.array(
        [
            [0, 2, 2],
            [1, 2, 2],
            [4, 2, 2],
            [5, 2, 2],
            [6, 2, 2],
            [6, 0, 2],
            [6, 0, 2],
            [-1, 4, 2],
        ],
        float,
    )
    support = np.ones((5, 6, 7), bool)
    support[2, 2, 3] = False
    for name, array in (("spline", spline), ("trace", trace), ("support", support)):
        np.save(root / name, array, allow_pickle=False)
    source = root / "curves.sqlite"
    with closing(sqlite3.connect(source)) as db:
        db.execute(
            "CREATE TABLE curves(id INTEGER PRIMARY KEY, points BLOB, source_id INTEGER, source_block INTEGER)"
        )
        for fid, points in reversed(CURVES.items()):
            for start in range(0, len(points) - 1, 256):
                buf = io.BytesIO()
                np.save(buf, points[start : start + 257], allow_pickle=False)
                db.execute(
                    "INSERT INTO curves VALUES(NULL,?,?,?)",
                    (buf.getvalue(), fid, start // 256),
                )
        db.commit()
    geometry = {"origin_xyz": ORIGIN.tolist(), "spacing_xyz": SPACING.tolist()}
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    result = long_pairs.build(
        root / "historical", source, digest, geometry, SHAPE, [1.0, 2.25]
    )
    np.testing.assert_equal(result, "COMPLETE")


def check_splines(root: Path, expected_long: np.ndarray) -> None:
    def read(name):
        return np.load(root / f"{name}.npy", allow_pickle=False)

    def compare(name, sequences):
        offsets = np.r_[0, np.cumsum([len(s) for s in sequences])]
        np.testing.assert_array_equal(read(name + "-offsets"), offsets, err_msg=name)
        np.testing.assert_array_equal(
            read(name), np.concatenate(sequences), err_msg=name
        )

    spline = read("spline")
    np.testing.assert_array_equal(read("arc"), long_pairs.arclength(spline))
    np.testing.assert_array_equal(read("arc-mm"), arclength(spline, 0.00864))
    low = np.array([0.1, -0.2, 0.3])
    high = np.array([2.0, 3.0, 4.0])
    for pitch in (0.125, 1.0, 172.8):
        key = str(int(pitch))
        compare("segments" + key, list(spline_samples(spline, low, high, pitch)))
        a, b = spline_pairs(spline, low, high, pitch)
        compare("short" + key, np.stack((a, b), axis=1))

    support = read("support")

    class Maps:
        shape = support.shape
        chunk = 8

        def load(self, key, names):
            return {"support": support}

    compare("pieces", list(supported_pieces(read("trace"), Maps())))
    geometry = {"origin_xyz": ORIGIN.tolist(), "spacing_xyz": SPACING.tolist()}
    catalog = long_pairs.LongPairs(root / "historical", geometry, SHAPE, verify=True)
    pairs = catalog.read(catalog.candidates((0, 0, 0), SHAPE))
    np.testing.assert_array_equal(pairs, expected_long)
    compare("long", pairs)


def run(root: Path) -> None:
    prepare_splines(root)
    recipe = {
        "schema": "sprezzatura-export-afv-v1",
        "source": {
            "source": "synthetic",
            "level": 0,
            "origin_xyz": ORIGIN.tolist(),
            "spacing_xyz": SPACING.tolist(),
            "shape": SHAPE,
        },
        "curves": [
            {"id": fid, "family": "H", "xyz_um": p.tolist()}
            for fid, p in reversed(CURVES.items())
        ],
    }
    (root / "recipe.json").write_text(json.dumps(recipe))
    rng = np.random.default_rng(42)
    n = 257
    a, b = rng.uniform(ORIGIN, UPPER, (2, n, 3))
    # Exercise coincident endpoints, shared corners, boundary nodes and
    # non-dyadic points on both sides of the same node plane.
    a[0] = b[0] = ORIGIN
    a[1], b[1] = UPPER, ORIGIN
    a[2] = np.nextafter(ORIGIN + SPACING, ORIGIN)
    b[2] = np.nextafter(ORIGIN + SPACING, UPPER)
    weights = rng.integers(0, 9, n) / 4
    lengths = rng.uniform(0, 2, n)
    groups = rng.choice([-1, 9, 519, 2**45, 2**52 + 3], n)
    targets = rng.normal(size=n)
    target = rng.normal(size=(*SHAPE, 3))
    confidence = rng.uniform(0.5, 2, SHAPE)
    fixed = np.full(SHAPE, np.nan)
    fixed.flat[[0, -1]] = [-1.125, 0.75]
    for name, data in {
        "a": a,
        "b": b,
        "weights": weights,
        "targets": targets,
        "groups": groups,
        "lengths": lengths,
        "target": target,
        "confidence": confidence,
        "fixed": fixed,
        "mask": np.ones(SHAPE, bool),
    }.items():
        np.save(root / name, data, allow_pickle=False)

    left, right, strength = historical_pairs()
    direct = StencilConstraints.pairs(a, b, *GRID, weight=weights, targets=targets)
    samples = StencilConstraints.consensus(a, groups, lengths, *GRID, weight=weights)
    afv = StencilConstraints.pairs(left, right, *GRID, weight=strength)
    cases = {"pairs": direct, "samples": samples, "afv": afv, "second": samples}
    consensus = consensus_constraints(a, groups, lengths, *GRID, weight=weights)
    terms = [
        pair_constraints(a, b, *GRID, weight=weights, targets=targets),
        consensus,
        pair_constraints(left, right, *GRID, weight=strength),
        consensus,
    ]
    empty = np.diff(terms[0].matrix.indptr) == 0
    check_pair_resolution(a, b, empty)
    np.save(root / "empty", empty, allow_pickle=False)
    invalid = empty.copy()
    invalid[1] = True
    np.testing.assert_raises(ValueError, check_pair_resolution, a, b, invalid)
    joined = concat_stencil_constraints([direct, samples, None, afv, samples])
    expected = combine_constraints(terms)
    expected.save(root / "combined-core.npz")
    centers = rng.uniform(0, 1, len(expected.weights))
    centers[expected.groups == 0] = 0
    np.save(root / "centers", centers, allow_pickle=False)
    replacement = rng.normal(size=len(expected.weights))
    np.save(root / "replacement", replacement, allow_pickle=False)
    for key, stencil in cases.items():
        stencil.save(root / f"{key}-core.npz")

    build = Path(os.environ["WF_SOLVER_LIBRARY"]).absolute().parent
    binary = build / "engine/src/workflow/workflow_field_inputs_test"
    digest = subprocess.check_output([binary, "--exchange", root], text=True).strip()
    check_afv(root / "export/fibres.afv")
    check_splines(
        root, np.stack((left[strength == 0.75], right[strength == 0.75]), axis=1)
    )
    endpoints = [
        np.stack(chain_pairs(points, lag), axis=1)
        for points in CURVES.values()
        for lag in (1.0, 2.25)
    ]
    np.testing.assert_array_equal(
        np.load(root / "endpoints.npy", allow_pickle=False), np.concatenate(endpoints)
    )
    matrix = QuadraticConstraints.load(root / "matrix.npz")
    np.testing.assert_equal(
        matrix.digest, QuadraticConstraints(sample_matrix(a, *GRID)).digest
    )
    for (name, stencil), term in zip(cases.items(), terms, strict=True):
        actual = StencilConstraints.load(root / f"{name}.npz")
        np.testing.assert_equal(actual.digest, stencil.digest, err_msg=name)
        keys = ("nodes", "coefficients", "weights", "targets", "groups")
        with np.load(root / f"{name}-folded.npz", allow_pickle=False) as folded:
            for key, member in zip(keys, stencil.canonical_rows(), strict=True):
                np.testing.assert_array_equal(
                    folded[key], member, err_msg=f"{name}/{key}"
                )
        csr = QuadraticConstraints.load(root / f"{name}-csr.npz")
        np.testing.assert_equal(csr.digest, term.digest, err_msg=name)
    np.testing.assert_equal(digest, expected.digest)
    np.testing.assert_equal(
        StencilConstraints.load(root / "joined.npz").digest, joined.digest
    )
    for name, values in (("revised", replacement), ("scalar", -1.25)):
        updated = QuadraticConstraints.load(root / f"{name}.npz")
        np.testing.assert_equal(updated.digest, expected.with_targets(values).digest)
    restored = QuadraticConstraints.load(root / "combined.npz")
    np.testing.assert_equal(restored.digest, expected.digest)
    reference, info = solve_field(
        target,
        confidence,
        SPACING,
        fixed=fixed,
        constraints=expected,
        kernel="eager",
        dtype="float64",
        device="cpu",
        rtol=1e-12,
    )
    if not info["converged"]:
        raise AssertionError("Core reference did not converge")
    field = np.load(root / "solution.npy", allow_pickle=False)
    np.testing.assert_allclose(field, reference, rtol=1e-10, atol=1e-10)
    for file, center_weights in (("centered", centers), ("residual", None)):
        actual_residual = np.load(root / f"{file}.npy", allow_pickle=False)
        np.testing.assert_array_equal(
            actual_residual, expected.residual(field, center_weights)
        )
    print(
        f"{len(left)} AFV pairs, {len(expected.weights)} stacked rows, "
        f"{digest}, maximum field difference {np.max(np.abs(field - reference)):.3g}"
    )


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        run(Path(folder))
