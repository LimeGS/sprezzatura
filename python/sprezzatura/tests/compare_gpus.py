"""Measure the pinned historical Core solver through its Python and Torch APIs."""

import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from itertools import count
from pathlib import Path
from threading import Barrier
from unittest.mock import patch
from uuid import UUID

CORE = Path(__file__).resolve().parents[3] / "components/core"
SHAPE = (20, 16, 16)
CHUNK = 8
# (CUDA workers, starting sweep, ending sweep). The last two share a journal.
TRIALS = ((1, 0, 3), (2, 0, 3), (1, 0, 1), (2, 1, 3))


def gpu_inventory(torch):
    """Bind the first two visible CUDA ordinals to distinct physical boards."""
    if not torch.version.cuda or torch.cuda.device_count() < 2:
        raise RuntimeError("two visible CUDA GPUs required")
    physical = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    )
    boards = {UUID(line.strip().removeprefix("GPU-")) for line in physical.splitlines()}
    devices = {}
    for index in (0, 1):
        props = torch.cuda.get_device_properties(index)
        identity = UUID(str(props.uuid).removeprefix("GPU-"))
        if not identity.int or identity not in boards:
            raise RuntimeError("cannot confirm physical CUDA GPU")
        devices[f"cuda:{index}"] = {
            "model": props.name,
            "uuid_sha256": hashlib.sha256(identity.bytes).hexdigest(),
        }
    if devices["cuda:0"]["uuid_sha256"] == devices["cuda:1"]["uuid_sha256"]:
        raise RuntimeError("two distinct CUDA GPUs required")
    return devices


def measure(head: str, root: Path) -> dict:
    sys.path[:0] = [str(CORE / "src"), str(CORE / "tests")]
    import block_solver
    import numpy as np
    import test_block_coarse as fixture
    import torch

    devices = gpu_inventory(torch)
    trials = []
    solve_field = block_solver.solve_field
    base = fixture.problem(root, shape=SHAPE, pairs=False)
    for width, first, last in TRIALS:
        selected = list(devices)[:width]
        seen = []
        events = []
        starts = count()
        ready = Barrier(width, timeout=30) if width == 2 else None

        def recorded(*args, seen=seen, starts=starts, ready=ready, **kwargs):
            # The first colour includes a serial warm-up. Synchronize the next
            # colour so one thread cannot drain the pool.
            if ready is not None and next(starts) in (2, 3):
                ready.wait()
            field, report = solve_field(*args, **kwargs)
            if str(field.device) != kwargs["device"] or field.dtype != torch.float64:
                raise RuntimeError("wrong device or precision in local solve")
            seen.append(str(field.device))
            return field, report

        def boundary(event, events=events, last=last):
            events.append((event.sweep, event.snapshot.checkpoint_sha256))
            return last == 1 and event.sweep == 1

        for dev in selected:
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        start = time.monotonic()
        folder = root / ("split" if first or last < 3 else str(width))
        with patch.object(block_solver, "solve_field", recorded):
            result = fixture.run(
                folder,
                base,
                CHUNK,
                sweeps=3,
                resume=bool(first),
                on_sweep=boundary,
                device=selected[0],
                local_workers=width,
                local_devices=selected,
                **fixture.COLOURED,
            )
        for dev in selected:
            torch.cuda.synchronize(dev)
        elapsed = time.monotonic() - start
        field, meta = fixture.field(folder)
        with (folder / "CHECKPOINT.json").open("rb") as checkpoint:
            digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
        if (
            len(result["completed_sweeps"]) != last
            or len(meta["progress"]["completed_sweeps"]) != last
            or not events
            or events[-1][1] != digest
            or field.shape != SHAPE
            or field.dtype != np.float64
            or not np.isfinite(field).all()
        ):
            raise RuntimeError("invalid published sweep or decoded GPU field")
        trials.append(
            {
                "elapsed": elapsed,
                "status": result["status"],
                "local_solves_converged": result["local_solves_converged"],
                "sweeps": [event[0] for event in events],
                "start_checkpoint": events[0][1],
                "end_checkpoint": events[-1][1],
                "field_sha256": hashlib.sha256(field.tobytes()).hexdigest(),
                "solves": Counter(seen),
                "peak_allocated_bytes": {
                    dev: torch.cuda.max_memory_allocated(dev) for dev in selected
                },
            }
        )
    return {
        "candidate": head,
        "devices": devices,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "trials": trials,
        "field_sha256": trials[0]["field_sha256"],
    }


if __name__ == "__main__":
    if sys.argv[1:] == ["--inventory"]:
        import torch

        gpu_inventory(torch)
    else:
        candidate, destination = sys.argv[1:]
        output = Path(destination)
        measurement = measure(candidate, output.parent)
        with output.open("x") as stream:
            json.dump(measurement, stream, allow_nan=False)
