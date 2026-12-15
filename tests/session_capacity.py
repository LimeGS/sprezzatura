"""Linux release-build regression for spill publication and checkpoint replay."""

import hashlib
import json
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def exercise(binary: Path, root: Path) -> None:
    # Opposite Y and Z differences cancel in the adjacency sum. The two
    # X neighbours cancel too, including zero neighbours at the endpoints.
    # Thus A f = diag(A) f, f[0] = 0 and one Jacobi PCG step is exact.
    shape = (2, 2, 57001)
    z, y, x = np.indices(shape)
    cosine = np.array([1, 0, -1, 0])[x % 4]
    expected = (y - z) * cosine
    # The solver averages endpoint targets on each edge.
    dx = (y - z) * np.array([0, -2, 0, 2])[x % 4]
    gradient = np.stack((dx, cosine, -cosine), axis=-1).astype(float)

    def save(name, data):
        path = root / (name + ".npy")
        np.save(path, data)
        return {
            "path": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    recipe = {
        "schema": "sprezzatura-native-v1",
        "frame": "lab",
        "sheet_step": 1,
        "calibration": "linear",
        "grid": {"shape_zyx": shape, "origin_xyz": [0, 0, 0], "spacing_xyz": [1, 1, 1]},
        "observations": {
            "target": save("target", gradient),
            "weights": save("weights", np.ones(shape)),
            "observed": save("mask", np.ones(shape, bool)),
        },
        "solver": {"mode": "session", "spill_rows": True},
    }
    config = root / "input.json"
    config.write_text(json.dumps(recipe))
    run = root / "run"

    def limit():
        resource.setrlimit(resource.RLIMIT_AS, (44 << 20, 44 << 20))

    def call(command, *args):
        return json.loads(
            subprocess.check_output(
                [binary, command, "--output", run, *args],
                env={"PATH": "/nonexistent", "TMPDIR": str(root)},
                preexec_fn=None if command == "run" else limit,
            )
        )

    paused = call("run", "--config", config, "--iterations", "0")
    if paused["status"] != "PAUSED":
        raise AssertionError(paused)
    solved = call("resume", "--iterations", "1")
    result = solved["result"]
    if (
        solved["status"] != "COMPLETE"
        or result["iterations"] != 1
        or result["residual"] != 0
        or not result["spill_rows"]
    ):
        raise AssertionError(solved)
    for flags in ((), ("--chunk", "64")):
        report = call("verify", *flags)
        if report["status"] != "COMPLETE" or report["result"] != result:
            raise AssertionError(report)
        if flags:
            audit = report["streamed"]
            windows = (shape[2] + 63) // 64
            if (
                audit["chunk"] != 64
                or audit["global_converged"] is not True
                or audit["residual"] != 0
                or audit["free_nodes"] != expected.size - 1
                or audit["observed_nodes"] != expected.size
                or audit["windows"] != windows
                or audit["paged_windows"] != windows
            ):
                raise AssertionError(audit)
    data = run / "field" / "data"
    np.testing.assert_array_equal(np.load(data / "field.npy"), expected)
    np.testing.assert_array_equal(np.load(data / "observed.npy"), np.ones(shape, bool))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        exercise(Path(sys.argv[1]).resolve(strict=True), Path(directory))
