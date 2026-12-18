"""Compare C++-verified generations with the installed CPU Core V-cycle."""

import argparse
import hashlib
import json
import subprocess
import tomllib
from importlib.metadata import version
from pathlib import Path

import field_amg
import numpy as np
import torch

# components/core/src/field_amg.py at the Core archive pinned in replay.sh.
SOURCE = "14666b3ade13a9efa56e70ef0d7d4ea94a003fa269c6cc14ed1bb5340cdaaa56"


def compare(case):
    shape = tuple(case["shape"])
    n = int(np.prod(shape))
    grid = np.arange(n).reshape(shape)
    expected = ((grid * 7) % 19 - 9) / 8
    mask = grid == 0
    weights = np.ones(shape)
    pairs = None
    if case["weighted_pairs"]:
        weights = 1 + (grid % 7) / 8
        mask |= grid % 29 == 17
        pairs = np.array([(i, n - 1 - i) for i in range(1, n // 2, 17)])
    matrix = field_amg.assemble_free_operator(
        weights, mask, pairs=pairs, lam=2.0, threads=1
    )
    amg = field_amg.AMGPreconditioner(
        matrix, shape, torch.tensor(mask), max_coarse=64, threads=1
    )
    rhs = matrix @ np.where(mask, 0, expected).ravel()
    reference = amg.apply(torch.tensor(rhs.reshape(shape))).numpy().ravel()
    np.testing.assert_array_equal(
        case.pop("initial"), np.where(mask, expected, 0).ravel()
    )
    np.testing.assert_array_equal(case.pop("residual"), rhs)
    direction = np.asarray(case.pop("direction"))
    np.testing.assert_allclose(
        direction, reference, rtol=0, atol=1e-10, equal_nan=False
    )
    if case["levels"] != amg.depth:
        raise ValueError("hierarchy depth mismatch")
    field = np.asarray(case.pop("field"))
    np.testing.assert_allclose(
        field, expected.ravel(), rtol=0, atol=1e-8, equal_nan=False
    )
    np.testing.assert_array_equal(field[mask.ravel()], expected[mask])
    case["direction_max_error"] = float(np.max(abs(direction - reference)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    core = Path(__file__).resolve().parents[2] / "components/core"
    project = tomllib.loads((core / "pyproject.toml").read_text())["project"]
    installed = version(project["name"])
    if installed != project["version"]:
        raise ValueError("wrong Core version")
    if hashlib.sha256(Path(field_amg.__file__).read_bytes()).hexdigest() != SOURCE:
        raise ValueError("wrong Core AMG source")
    torch.set_num_threads(1)
    runner = Path(__file__).with_name("run.sh")
    result = json.loads(
        subprocess.check_output(
            ["bash", runner, "amg_oracle", args.binary, "--vectors"]
        )
    )
    shapes = (
        (1, 1, 41),
        (1, 1, 129),
        (5, 9, 11),
        (8, 9, 13),
        (16, 16, 16),
        (16, 16, 32),
    )
    expected = [
        (list(shape), weighted) for shape in shapes for weighted in (False, True)
    ]
    if [(c["shape"], c["weighted_pairs"]) for c in result["cases"]] != expected:
        raise ValueError("unexpected AMG cases")
    for case in result["cases"]:
        compare(case)
    result.pop("reference")
    result.update(
        core_version=installed, field_amg_sha256=SOURCE, torch=torch.__version__
    )
    print(json.dumps(result, allow_nan=False))
