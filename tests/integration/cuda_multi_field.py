"""Compare native block solves and sweep recovery on CUDA devices 0 and 1."""

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Lock
from types import CodeType

import numpy as np
import sprezzatura.field as sdk
from block_solver import SweepCommitted, native_solver_identity, solve_blocks
from field_sources import NpyObservations
from field_store import BlockStore, checkpoint_snapshot

SHAPE = (8, 16, 64)
CHUNK = 8
ORDER = list(np.ndindex(tuple(n // CHUNK for n in SHAPE)))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observations(root: Path) -> NpyObservations:
    target = np.empty((*SHAPE, 3), np.float32)
    target[...] = (0.125, -0.0625, 0.03125)
    weights = (4 + np.indices(SHAPE).sum(axis=0) % 9).astype(np.float32) / 8
    arrays = {"target": target, "weights": weights, "observed": np.ones(SHAPE, bool)}
    files = {name: root / f"{name}.npy" for name in arrays}
    for name, values in arrays.items():
        np.save(files[name], values)
    return NpyObservations(
        *files.values(), {name: digest(path) for name, path in files.items()}
    )


@contextmanager
def receipts(workers: int) -> Iterator[list[dict]]:
    # Monitor actual SDK returns on all worker threads. Neither probes nor
    # failed calls return through solve_field, so neither counts as a solve.
    monitor = sys.monitoring
    tool = monitor.PROFILER_ID
    event = monitor.events.PY_RETURN
    start = monitor.events.PY_START
    code = sdk.solve_field.__code__
    calls: list[dict] = []
    lock = Lock()

    # The imported pool creates workers on demand. Slow block preparation can
    # otherwise let one worker drain every job, even with two idle GPUs.
    # Leave the first, serial warm-up alone. The next two solves belong to
    # the same colour and must reach the SDK together before either proceeds.
    ready = Barrier(workers, timeout=30)
    started = 0

    def coordinate(_code: CodeType, _offset: int) -> None:
        nonlocal started
        with lock:
            started += 1
            rendezvous = 1 < started <= 1 + workers
        if rendezvous:
            ready.wait()

    def record(_code: CodeType, _offset: int, result: tuple) -> None:
        with lock:
            calls.append(dict(result[1]))

    monitor.use_tool_id(tool, "native-field-hardware-check")
    try:
        monitor.register_callback(tool, event, record)
        if workers > 1:
            monitor.register_callback(tool, start, coordinate)
            event_mask = event | start
        else:
            event_mask = event
        monitor.set_local_events(tool, code, event_mask)
        yield calls
    finally:
        monitor.set_local_events(tool, code, 0)
        monitor.register_callback(tool, event, None)
        if workers > 1:
            monitor.register_callback(tool, start, None)
        monitor.free_tool_id(tool)


def run(
    root: Path,
    source: NpyObservations,
    devices: tuple[str, ...],
    implementation: dict[str, str],
    dtype: sdk.Precision,
    *,
    resume: bool = False,
    pause: bool = False,
) -> dict[str, int]:
    previous = checkpoint_snapshot(root).checkpoint_sha256 if resume else None
    sweeps = []

    def boundary(event: SweepCommitted) -> bool:
        if not sweeps and previous and event.snapshot.checkpoint_sha256 != previous:
            raise AssertionError("resume changed the checkpoint before the first solve")
        sweeps.append(event.sweep)
        return pause and event.sweep == 1

    with receipts(len(devices)) as calls:
        result = solve_blocks(
            root,
            shape=SHAPE,
            chunk=CHUNK,
            identity={"fixture": "weighted-ramp", "inputs": source.identity},
            load_observations=source,
            origin_xyz=(0, 0, 0),
            spacing_xyz=(2, 3, 5),
            order=ORDER,
            sweeps=2,
            halo=1,
            checkpoint="sweep",
            colours=8,
            dtype=dtype,
            preconditioner="jacobi",
            kernel="native",
            rtol=1e-10 if dtype == "float64" else 1e-5,
            maxiter=500,
            device=devices[0],
            local_workers=len(devices),
            local_devices=devices,
            resume=resume,
            on_sweep=boundary,
        )
    expected = len(ORDER) * (1 if resume or pause else 2)
    kernel = implementation["kernel"]
    manifest = checkpoint_snapshot(root).manifest
    if (
        sweeps != list(range(int(resume), 2 if pause else 3))
        or result["status"]
        != ("CHECKPOINTED_STOP" if pause else "SWEEP_BUDGET_REACHED")
        or not result["local_solves_converged"]
        or result["native_solver"] != implementation
        or result["solver_kernels"] != {kernel: expected}
        or manifest["identity"]["kernel"] != "native"
        or manifest["identity"]["dtype"] != dtype
        or manifest["identity"]["native_solver"] != implementation
        or len(calls) != expected
    ):
        raise AssertionError((sweeps, len(calls), result))
    counts: Counter[str] = Counter()
    for info in calls:
        if (
            info["backend"] != "native"
            or info["kernel"] != kernel
            or "kernel_fallback" in info
            or info["library_sha256"] != implementation["library_sha256"]
            or info["dtype"] != dtype
            or info["preconditioner"] != "jacobi"
            or not info["converged"]
            or info["iterations"] <= 0
        ):
            raise AssertionError(info)
        counts[info["device"]] += 1
    if set(counts) != set(devices):
        raise AssertionError(f"expected work on {devices}, observed {counts}")
    return dict(counts)


def state(root: Path) -> tuple[np.ndarray, dict]:
    manifest = checkpoint_snapshot(root).manifest
    with BlockStore(root, SHAPE, CHUNK, manifest["identity"], resume=True) as store:
        field = store.read((0, 0, 0), SHAPE)
        support = store.read_observed((0, 0, 0), SHAPE)
    if (
        not support.all()
        or not np.isfinite(field).all()
        or not field.any()
        or field.flat[0] != 0
    ):
        raise AssertionError("invalid decoded field or support")
    return field, {
        "identity": manifest["identity"],
        "chunks": {k: v["sha256"] for k, v in manifest["chunks"].items()},
        "sweeps": manifest["progress"]["completed_sweeps"],
        "sources": manifest["progress"]["source_receipts"],
    }


def check(library: Path, root: Path, dtype: sdk.Precision) -> None:
    os.environ["WF_CUDA_LIBRARY"] = str(library)
    one = ("cuda:0",)
    both = ("cuda:0", "cuda:1")
    identity = native_solver_identity("cuda:0", both, probe=False, dtype=dtype)
    expected = {
        "engine": "native-blocks-v1",
        "engine_sha256": digest(Path(os.environ["WF_SOLVER_LIBRARY"])),
        "backend": "native",
        "kernel": "native-cuda-v1",
        "library_sha256": digest(library),
        "adapter_sha256": digest(Path(sdk.__file__)),
    }
    if any(identity[k] != value for k, value in expected.items()):
        raise AssertionError("wrong native field implementation")
    for device in both:
        if sdk.library_digest(device, dtype=dtype) != identity["library_sha256"]:
            raise AssertionError(f"wrong CUDA field library on {device}")
    source = observations(root)
    counts = {"one": run(root / "one", source, one, identity, dtype)}
    counts["two"] = run(root / "two", source, both, identity, dtype)
    for label, first, second in (("1-2", one, both), ("2-1", both, one)):
        path = root / label
        counts[f"{label}-first"] = run(path, source, first, identity, dtype, pause=True)
        counts[f"{label}-resume"] = run(
            path, source, second, identity, dtype, resume=True
        )

    expected, metadata = state(root / "one")
    for label in ("two", "1-2", "2-1"):
        field, actual = state(root / label)
        np.testing.assert_array_equal(field, expected)
        if actual != metadata:
            raise AssertionError(
                f"checkpoint payloads or sweep history differ for {label}"
            )
    print(
        json.dumps(
            {
                **identity,
                "dtype": dtype,
                "solves": counts,
                "field_sha256": hashlib.sha256(expected.tobytes()).hexdigest(),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    options = parser.parse_args()
    for dtype in ("float64", "float32"):
        with TemporaryDirectory(prefix=f"cuda-multi-field-{dtype}-") as directory:
            check(options.library.resolve(strict=True), Path(directory), dtype)
