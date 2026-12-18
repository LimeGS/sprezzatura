"""Compare the C++ interior sweep with an explicitly selected Core checkout."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.oracles import oracle


def python_sweep(core, data):
    import field_block_coarse
    import numpy as np
    import scipy.sparse as sp

    if (
        Path(field_block_coarse.__file__).resolve()
        != core.resolve() / "src/field_block_coarse.py"
    ):
        raise ValueError("unexpected transfer module")
    shape = tuple(data["shape"])
    space = field_block_coarse.CoarseSpace(shape, 3)
    points = np.stack(np.unravel_index(data["free"], shape), axis=-1)
    transfer = space.rows(points)
    matrix = sp.csr_matrix(np.asarray(data["matrix"], dtype=float))
    space.matrix = transfer.T @ matrix @ transfer
    solve, _ = space.solver(direct_limit=64)
    values = transfer @ solve(transfer.T @ np.asarray(data["rhs"], dtype=float))
    for i, b in enumerate(data["rhs"]):
        values[i] += (b - (matrix.getrow(i) @ values).item()) / matrix[i, i]
    errors = [
        abs(data["field"][i] - v) for i, v in zip(data["free"], values, strict=True)
    ]
    if not all(map(math.isfinite, errors)) or max(errors) >= 1e-11:
        raise ValueError("legacy coarse transfer differs")
    return float(max(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--core", type=Path)
    args = parser.parse_args()
    cmd = ["bash", oracle.RUN, "schwarz_oracle", args.binary]
    if not args.core:
        raise SystemExit(subprocess.call(cmd))
    oracle.core_result(args.core, oracle.frozen("ramp")[0])
    result = json.loads(subprocess.check_output([*cmd, "--transfer"]))
    result["python_sweep_error"] = python_sweep(args.core, result.pop("transfer"))
    result["core_tree"] = oracle.CORE_TREE
    print(json.dumps(result, allow_nan=False))
