"""E2 experiment on a fixed physical objective with and without a tile seed."""

import argparse
import csv
import json
import math
import os
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as clock

ROOT = Path(__file__).resolve().parents[1]
if __name__ in ("__main__", "__mp_main__"):
    sys.path.insert(0, str(ROOT))

from benchmarks import paired
from tools.oracles import tiles_oracle as tiles

SHAPE = (5, 5, 48)
WIDTH = 96
BUDGET = 32
RTOL = 1e-9
TURNS = 1e-8


def rows(shape, observations, seed, slope):
    """Encode the same physical least squares in coordinates u = seed + d."""
    z, y, x = shape
    n = z * y * x
    paired.require(n == len(observations) == len(seed), "incomplete support")
    paired.require(
        all(math.isfinite(v) for v in (*observations, *seed, slope)), "nonfinite input"
    )
    count = 4 * n - x * y - x * z - y * z
    yield f"WFROWS1 {z} {y} {x} 0 {count}\n"
    for i, target in enumerate(observations):
        yield f"1 {target - seed[i]:.17g} 1 {i} 1\n"
        for step, extent, value in ((1, x, slope), (x, y, 0), (x * y, z, 0)):
            if i // step % extent < extent - 1:
                j = i + step
                rhs = value - (seed[j] - seed[i])
                yield f"0.25 {rhs:.17g} 2 {i} -1 {j} 1\n"


def prepare(folder, data, seed, slope):
    folder.mkdir()
    source = folder / "problem.rows"
    source.write_text(
        "".join(rows(data.shape, data.ravel().tolist(), seed.ravel().tolist(), slope))
    )
    return paired.digest(source)


def solve(exe, folder, problem, shape, sweep=None):
    cmd = [exe]
    if sweep is not None:
        cmd += ["--block-size", str(WIDTH)]
    cmd += [
        "solve" if sweep in (None, 1) else "resume",
        "problem.rows",
        "state",
        "128" if sweep is None else "1",
    ]
    raw = subprocess.check_output(cmd, cwd=folder, timeout=60)
    receipt = json.loads(raw)
    validate(receipt, problem, shape, sweep)
    import numpy as np

    field = np.asarray(receipt["field"], dtype=float)
    paired.require(
        field.shape == (math.prod(shape),) and np.isfinite(field).all(), "invalid field"
    )
    return field.reshape(shape)


def validate(receipt, problem, shape, sweep):
    paired.require(
        receipt["backend"] == "cpu"
        and receipt["precision"] == "float64"
        and receipt["problem_sha256"] == problem
        and type(receipt.get("nodes")) is int
        and receipt["nodes"] == math.prod(shape)
        and type(receipt.get("iterations")) is int
        and "coarse_factor" not in receipt,
        "wrong solve identity",
    )
    if sweep is None:
        paired.require(
            receipt["method"] == "jacobi-pcg" and receipt["converged"] is True,
            "tile did not converge",
        )
    else:
        paired.require(
            receipt["method"] == "multiplicative-schwarz"
            and type(receipt.get("block_size")) is int
            and type(receipt.get("blocks")) is int
            and receipt["blocks"] == (math.prod(shape) + WIDTH - 1) // WIDTH
            and receipt["block_size"] == WIDTH
            and receipt["iterations"] == sweep,
            "wrong global sweep",
        )


def initialize(exe, root, data):
    """Solve both tiles independently and use the actual CLI overlap merge."""
    import numpy as np
    from winding_field import scroll
    from winding_field.artifacts import Tiles
    from winding_field.util import atomic_json

    prior = root / "prior"
    coarse = 2.125 - np.indices((3, 3, 25))[2] / 8
    _, sha = tiles.write_field(prior, coarse, np.ones_like(coarse, bool), 0, 4)
    entries = []
    inputs = []
    for k, start in enumerate((0, 16)):
        sign = 1 - 2 * k
        local = data[:, :, start : start + 32]
        folder = root / f"solve-{k}"
        problem = prepare(folder, sign * local, np.zeros_like(local), -sign / 16)
        inputs.append(problem)
        field = solve(exe, folder, problem, local.shape)
        run = root / "tiles" / tiles.IDS[k]
        geom, _ = tiles.write_field(run, field, np.ones_like(field, bool), start, 2)
        atomic_json(run / "RUN.json", {"stages": {"field": {}}})
        atomic_json(run / "PREPARED.json", dict(geom, surface_method="winding-surface"))
        maps = Tiles(run / "maps", local.shape, 64, identity="synthetic")
        try:
            phase = (1 + np.cos(2 * np.pi * (local - 0.25))) / 2
            maps.write((0, 0, 0), {"surface_phase": phase.astype("f4")})
        finally:
            maps.close()
        entries.append(
            {
                "id": tiles.IDS[k],
                "key": [0, 0, k],
                "supported": True,
                "nodes_lo": [0, 0, start],
                "nodes_hi": [4, 4, start + 31],
                "core_lo": [0, 0, 24 * k],
                "core_hi": [4, 4, 24 * k + 23],
            }
        )
    grid = {
        "shape_zyx": list(SHAPE),
        "origin_zyx_um": [0] * 3,
        "spacing_um": 2,
        "voxel_lo_zyx": [0] * 3,
        "ratio": 1,
    }
    atomic_json(
        root / "TILES.json",
        {
            "schema": "winding-scroll-plan-v1",
            "grid": grid,
            "surface_model": "winding-surface",
            "tiles": entries,
            "overlap_nodes": 8,
            "coarse": {"path": str(prior), "checkpoint_sha256": sha},
        },
    )
    boundary = clock()
    output = root / "merged"
    result = scroll.merge(
        argparse.Namespace(
            plan=root, output=output, workers=1, allow_missing=False, join="overlap"
        )
    )
    meta = paired.load(output / "FIELD.json")
    sync = meta["join"]["sign_sync"]
    paired.require(
        result["status"] == "MERGED"
        and meta["join"]["pairs"] == 1
        and not meta["global_converged"]
        and sync["signs"] == dict(zip(tiles.IDS, (1, -1), strict=True))
        and sync["component_details"][0]["anchor"] == "coarse",
        "incorrect tile join",
    )
    return read_seed(output), boundary, inputs


def read_seed(output: Path):
    import numpy as np
    from winding_field.field import open_field

    with open_field(output) as source:
        seed, mask = source.read([0] * 3, SHAPE)
    paired.require(
        seed.shape == mask.shape == SHAPE and mask.all() and np.isfinite(seed).all(),
        "tile support changed",
    )
    return seed


def residual(field, data, trend):
    from scipy.ndimage import laplace

    return field - data - 0.25 * laplace(field - trend, mode="reflect")


def independent(data, trend):
    """Neumann grid diagonalization, independent of row encoding and solver."""
    import numpy as np
    from scipy.fft import dctn, idctn

    eigen = np.zeros_like(data)
    for i, n in enumerate(data.shape):
        shape = [1] * 3
        shape[i] = n
        eigen += np.sin(np.arange(n) * np.pi / (2 * n)).reshape(shape) ** 2
    return trend + idctn(dctn(data - trend, norm="ortho") / (1 + eigen), norm="ortho")


def generations(directory: Path, digest: str, steps: int) -> list[str]:
    """Bind each durable generation to the correction problem and its cursor."""
    found = {}
    for path in directory.iterdir():
        if path.name == "CURRENT":
            continue
        paired.require(path.name == paired.digest(path), "checkpoint digest changed")
        with path.open("rb") as stream:
            header = stream.readline(128).decode("ascii").split()
        paired.require(
            len(header) == 4 and header[:3] == ["WFSCHWARZ1", str(WIDTH), digest],
            "wrong checkpoint problem or partition",
        )
        cursor = int(header[3])
        paired.require(cursor not in found, "duplicate checkpoint cursor")
        found[cursor] = path.name
    paired.require(
        set(found) == set(range(steps + 1)), "incomplete checkpoint sequence"
    )
    chain = [found[i] for i in range(steps + 1)]
    paired.require(
        (directory / "CURRENT").read_bytes() == chain[-1].encode(),
        "wrong committed generation",
    )
    return chain


def trial(exe, folder, data, trend, expected, scale, warm):
    import numpy as np

    t0 = clock()
    if warm:
        seed, boundary, inputs = initialize(exe, folder, data)
    else:
        seed, boundary, inputs = np.zeros_like(data), t0, []
    t1 = clock() if warm else t0
    initial = float(np.linalg.norm(residual(seed, data, trend)) / scale)
    paired.require(
        math.isfinite(initial) and initial > RTOL if warm else initial == 1,
        "invalid starting residual",
    )
    work = folder / "global"
    digest = prepare(work, data, seed, -1 / 16)
    for sweep in range(1, BUDGET + 1):
        delta = solve(exe, work, digest, SHAPE, sweep)
        field = seed + delta
        relative = float(np.linalg.norm(residual(field, data, trend)) / scale)
        if relative <= RTOL:
            break
    else:
        raise ValueError("global tolerance not reached")
    verified = clock()
    error = np.abs(field - expected)
    paired.require(error.max() <= TURNS, "field differs from Neumann solution")
    objective = float(
        np.sum((field - data) ** 2)
        + 0.25 * sum(np.sum(np.diff(field - trend, axis=i) ** 2) for i in range(3))
    )
    target = folder / "field.npy"
    with target.open("xb") as stream:
        np.save(stream, field, allow_pickle=False)
        stream.flush()
        os.fsync(stream)
    paired.require(
        np.array_equal(np.load(target, allow_pickle=False), field),
        "published field changed",
    )
    output_sha = paired.digest(target)
    seed_sha = paired.fingerprint(seed.tolist())
    end = clock()
    return {
        "run": {"elapsed_ns": verified - t0},
        "check": {"elapsed_ns": end - verified},
        "times_ns": {
            "tiles": boundary - t0,
            "merge": t1 - boundary if warm else 0,
            "schwarz": verified - t1,
            "verify_publish": end - verified,
            "total": end - t0,
        },
        "local_sha256": inputs,
        "seed_sha256": seed_sha,
        "correction_sha256": digest,
        "generations": generations(work / "state", digest, sweep),
        "output_sha256": output_sha,
        "initial_relative_residual": initial,
        "relative_residual": relative,
        "energy": objective,
        "max_error_turns": float(error.max()),
        "worst_zyx": list(map(int, np.unravel_index(error.argmax(), SHAPE))),
        "sweeps": sweep,
    }


def fixture():
    import numpy as np

    z, y, x = np.indices(SHAPE)
    trend = 2.125 - x / 16
    data = trend + ((3 * x + 5 * y + 7 * z) % 13 - 6) / 256
    scale = float(np.linalg.norm(residual(np.zeros_like(data), data, trend)))
    expected = independent(data, trend)
    paired.require(
        np.linalg.norm(residual(expected, data, trend)) / scale < 1e-13,
        "invalid reference",
    )
    return data, trend, expected, scale


def identity(sample: dict) -> dict:
    return {
        k: sample[k]
        for k in (
            "local_sha256",
            "seed_sha256",
            "correction_sha256",
            "generations",
            "output_sha256",
            "sweeps",
        )
    }


def audit(exe: Path, folder: Path, role: str) -> None:
    """Measure one fresh process per arm, then replay continuously outside timing."""
    import numpy as np

    tiles.identity(None)
    folder.mkdir()
    data, trend, expected, scale = fixture()
    warm = role == "candidate"
    trial_result = trial(exe, folder, data, trend, expected, scale, warm)
    units = 1 if sys.platform == "darwin" else 1024
    rss = {
        label: resource.getrusage(who).ru_maxrss * units
        for label, who in (
            ("adapter", resource.RUSAGE_SELF),
            ("largest_child", resource.RUSAGE_CHILDREN),
        )
    }
    work = folder / "global"
    digest = trial_result["correction_sha256"]
    seed = read_seed(folder / "merged") if warm else np.zeros_like(data)
    paired.require(
        paired.fingerprint(seed.tolist()) == trial_result["seed_sha256"]
        and paired.digest(work / "problem.rows") == digest,
        "restart input drift",
    )
    sweep = trial_result["sweeps"]
    cmd = [exe, "--block-size", str(WIDTH)]
    for mode, state in (("solve", "continuous"), ("resume-to", "state")):
        raw = subprocess.check_output(
            [*cmd, mode, "problem.rows", state, str(sweep)], cwd=work, timeout=60
        )
        receipt = json.loads(raw)
        validate(receipt, digest, SHAPE, sweep)
        paired.require(
            generations(work / state, digest, sweep) == trial_result["generations"],
            "checkpoint drift after restart",
        )
        field = seed + np.asarray(receipt["field"], dtype=float).reshape(SHAPE)
        paired.require(
            np.array_equal(field, np.load(folder / "field.npy", allow_pickle=False)),
            "reloaded seed and correction did not recover the field",
        )
    paired.publish(
        folder / "restart.json",
        {"role": role, "identity": identity(trial_result), "peak_rss_bytes": rss},
    )


def run(exe, output):
    modules = tiles.identity(None)
    import numpy as np
    import scipy

    output.mkdir()
    data, trend, expected, scale = fixture()
    physical = prepare(output / "objective", data, np.zeros_like(data), -1 / 16)
    spec = {
        "case": "tiles-schwarz-e2",
        "warmups": 2,
        "pairs": 10,
        "seed": 723,
        "rtol": RTOL,
        "max_error_turns": TURNS,
        "budget": BUDGET,
        "block_size": WIDTH,
        "platform_revision": subprocess.check_output(
            ["git", "-C", ROOT, "rev-parse", "HEAD"], text=True
        ).strip(),
        "command": sys.argv,
        "requested_backend": "cpu",
        "effective_backend": "cpu",
        "shape": SHAPE,
        "modules": modules,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "objective_sha256": physical,
        "binary_sha256": paired.digest(exe),
        "harness_sha256": paired.digest(Path(__file__)),
        "paired_sha256": paired.digest(Path(paired.__file__)),
        "oracle_sha256": paired.digest(Path(tiles.__file__)),
        "host": paired.host()
        | {
            "timing": "prepared observations through independent check and publication, ns",
            "restart": "separate fresh process per arm, single-sweep resumes vs continuous",
            "memory": "peak RSS bytes per fresh adapter and largest child before continuous replay",
        },
        "bootstrap_replicates": paired.REPLICATES,
    }
    paired.publish(output / "protocol.json", spec)
    records = []
    for stage, index, role in paired.schedule(spec):
        folder = output / f"{stage}-{index}-{role}"
        folder.mkdir()
        sample = {"stage": stage, "pair": index, "role": role, "artifacts": folder.name}
        try:
            sample.update(
                trial(exe, folder, data, trend, expected, scale, role == "candidate")
            )
            paired.require(
                (sample["correction_sha256"] == physical) == (role == "reference"),
                "wrong seed",
            )
            sample["status"] = "PASS"
        except Exception as exc:
            paired.publish(
                folder / "sample.json", sample | {"status": "FAIL", "error": str(exc)}
            )
            raise
        paired.publish(folder / "sample.json", sample)
        records.append(sample)
    audits = {}
    for role in ("reference", "candidate"):
        folder = output / f"restart-{role}"
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                str(Path(__file__).resolve()),
                exe,
                folder,
                "--audit",
                role,
            ],
            check=True,
        )
        restart = paired.load(folder / "restart.json")
        paired.require(
            restart["role"] == role
            and all(
                identity(r) == restart["identity"] for r in records if r["role"] == role
            ),
            "irreproducible tile experiment",
        )
        audits[role] = restart
    paired.require(
        paired.digest(exe) == spec["binary_sha256"]
        and paired.digest(output / "objective/problem.rows") == physical,
        "identity drift",
    )
    paired.publish(output / "samples.json", records)
    report = paired.summarize(spec, records)
    report["restart"] = audits
    report["numerical_status"] = "PASS"
    paired.publish(output / "report.json", report)
    with (output / "samples.csv").open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "stage",
                "pair",
                "role",
                "sweeps",
                "tiles_ns",
                "merge_ns",
                "schwarz_ns",
                "verify_publish_ns",
                "total_ns",
                "relative_residual",
                "max_error_turns",
            ]
        )
        for r in records:
            writer.writerow(
                [
                    r["stage"],
                    r["pair"],
                    r["role"],
                    r["sweeps"],
                    *r["times_ns"].values(),
                    r["relative_residual"],
                    r["max_error_turns"],
                ]
            )
    print(paired.encode(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--audit",
        choices=("reference", "candidate"),
        help="run a single independent memory and restart check",
    )
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    if args.audit:
        audit(binary, args.output.resolve(), args.audit)
    else:
        run(binary, args.output.resolve())
