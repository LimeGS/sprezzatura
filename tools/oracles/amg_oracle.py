"""Compare WFAMG1 with the installed CPU Core V-cycle and exact graph fields."""

import argparse
import hashlib
import json
import re
import runpy
import subprocess
import tempfile
import tomllib
from importlib.metadata import version
from pathlib import Path

import field_amg
import numpy as np
import torch


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def graph(rows, shape, weighted):
    """Manufacture consistent, dyadic differences with a known gauge."""
    n = int(np.prod(shape))
    grid = np.arange(n).reshape(shape)
    weights = 1 + (grid % 7) / 8 if weighted else np.ones(shape)
    expected = ((grid * 7) % 19 - 9) / 8
    mask = grid == 0
    if weighted:
        mask |= grid % 29 == 17
    edges = []
    for d in range(3):
        axis = np.moveaxis(grid, d, 0)
        for i, j in zip(axis[:-1].flat, axis[1:].flat, strict=True):
            edges.append((i, j, (weights.flat[i] + weights.flat[j]) * 0.5))
    pairs = None
    if weighted:
        pairs = np.array([(i, n - 1 - i) for i in range(1, n // 2, 17)])
        edges.extend((i, j, 2.0) for i, j in pairs)
    with rows.open("w", encoding="ascii") as stream:
        print("WFROWS1", *shape, mask.sum(), len(edges), file=stream)
        for i in np.flatnonzero(mask):
            print(i, expected.flat[i], file=stream)
        for i, j, g in edges:
            print(g, expected.flat[j] - expected.flat[i], 2, i, -1, j, 1, file=stream)
    return expected, mask, weights, pairs


def probe(exe, folder, shape, weighted):
    rows = folder / "graph.rows"
    expected, mask, weights, pairs = graph(rows, shape, weighted)
    directory = folder / "session"

    def run(op, count):
        command = [exe, "--amg", op, rows, directory, str(count)]
        return json.loads(subprocess.check_output(command))

    start = run("solve", 0)
    generation = (directory / "CURRENT").read_text()
    require(re.fullmatch("[0-9a-f]{64}", generation), "invalid generation")
    path = directory / generation
    require(digest(path) == generation, "checkpoint hash mismatch")
    lines = path.read_text().splitlines()
    require(len(lines) == 4, "incomplete checkpoint")
    require(lines[0] == f"WFAMG1 {start['problem_sha256']} 0", "wrong solver or cursor")
    initial, residual, direction = [
        np.array([float(token) for token in line.split()]) for line in lines[1:]
    ]
    # Independently assemble the free operator using nodal weights and
    # nonlocal pair indices. Neither input rows nor native vectors enter it.
    matrix = field_amg.assemble_free_operator(
        weights, mask, pairs=pairs, lam=2.0, threads=1
    )
    amg = field_amg.AMGPreconditioner(
        matrix, shape, torch.tensor(mask), max_coarse=64, threads=1
    )
    rhs = matrix @ np.where(mask, 0, expected).ravel()
    reference = amg.apply(torch.tensor(rhs.reshape(shape))).numpy().ravel()
    np.testing.assert_array_equal(initial, np.where(mask, expected, 0).ravel())
    np.testing.assert_array_equal(residual, rhs)
    np.testing.assert_allclose(
        direction, reference, rtol=0, atol=1e-10, equal_nan=False
    )
    require(start["amg_levels"] == amg.depth, "hierarchy depth mismatch")
    require(start["method"] == "amg-pcg", "unexpected method")
    result = run("resume", 128)
    require(result["converged"], "failed to converge")
    field = np.asarray(result["field"])
    np.testing.assert_allclose(
        field, expected.ravel(), rtol=0, atol=1e-8, equal_nan=False
    )
    np.testing.assert_array_equal(field[mask.ravel()], expected[mask])
    return {
        "shape": shape,
        "weighted_pairs": weighted,
        "levels": amg.depth,
        "iterations": result["iterations"],
        "direction_max_error": float(np.max(abs(direction - reference))),
        "field_max_error": float(np.max(abs(field - expected.ravel()))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    exe = parser.parse_args().binary.resolve()
    core = Path(__file__).resolve().parents[2] / "components/core"
    project = tomllib.loads((core / "pyproject.toml").read_text())["project"]
    installed = version(project["name"])
    require(installed == project["version"], "wrong Core version")
    modules = runpy.run_path(str(core.parents[1] / "tools/repo/sources.py"))[
        "core_modules"
    ]()
    source_hash = hashlib.sha256(modules["field_amg.py"]).hexdigest()
    require(digest(Path(field_amg.__file__)) == source_hash, "wrong Core AMG source")
    torch.set_num_threads(1)
    cases = []
    shapes = (
        (1, 1, 41),
        (1, 1, 129),
        (5, 9, 11),
        (8, 9, 13),
        (16, 16, 16),
        (16, 16, 32),
    )
    for shape in shapes:
        for weighted in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                cases.append(probe(exe, Path(tmp), shape, weighted))
    print(
        json.dumps(
            {
                "status": "PASS",
                "binary_sha256": digest(exe),
                "core_version": installed,
                "field_amg_sha256": source_hash,
                "torch": torch.__version__,
                "cases": cases,
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
