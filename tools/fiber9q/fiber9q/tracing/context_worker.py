"""Run a fresh native process for each (checkpoint, context) pair."""

import json
import math
import re
import subprocess
import threading
import uuid
from collections import deque
from contextlib import nullcontext

from .context_memory import ProcessMemory


class CudaMemoryError(RuntimeError):
    """A recognized allocation failure affects just the current configuration."""


def check_profile(row, record, identity):
    """Bind the measurements to the same CT, tile, precision and device."""
    gpu = identity["device"] == "cuda"
    peak = record["pool_peak_bytes"]
    times = record["window_ms"]
    if (
        record["side"] != identity["side"]
        or record["zyx"] != row["shape"]
        or len(times) != record["windows"]
        or any(not math.isfinite(t) or t <= 0 for t in times)
        or (gpu and (type(peak) is not int or peak < 1))
        or (not gpu and peak is not None)
        or not 0 < record["network_s"] <= record["predict_ridge_s"] + 1e-5
        or not 0 <= record["warmup_s"] < math.inf
        or not record["worker_session"]
    ):
        raise ValueError("Invalid native context measurement")
    observed = record["process_peak_bytes"]
    if observed is None:
        if record["memory_samples"] != 0 or record["memory_source"] != "unavailable":
            raise ValueError("Inconsistent process memory samples")
    elif (
        not gpu
        or type(observed) is not int
        or observed <= 0
        or record["memory_samples"] < 1
        or record["memory_source"] != "nvml"
    ):
        raise ValueError("Invalid process memory sample")


def _messages(pipe, tail):
    # Keep JSON and driver messages on separate streams. Avoid flooding the
    # notebook with one progress line per 25 windows for the large 96³ pass.
    for line in pipe:
        s = line.strip()
        m = re.fullmatch(r"(\d+)/\d+ ventanas", s)
        if not m:
            tail.append(s)
        if not m or int(m[1]) % 100 == 0:
            print(line, end="", flush=True)


def profile_stream(cmd, rows, consume):
    """One warm-up per worker, then one complete measurement per missing cube."""
    session = uuid.uuid4().hex
    tail = deque(maxlen=12)
    gpu = cmd[1] == "cuda"
    with subprocess.Popen(
        cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as worker:
        log = threading.Thread(
            target=_messages, args=(worker.stderr, tail), daemon=True
        )
        log.start()
        try:
            watch = ProcessMemory(worker.pid) if gpu else nullcontext()
            with watch as memory:
                count = 0
                for line in worker.stdout:
                    if count == len(rows):
                        raise ValueError("Unexpected extra cube from native worker")
                    item = json.loads(line)
                    observed = (
                        memory.snapshot()
                        if memory
                        else {
                            "process_peak_bytes": None,
                            "memory_samples": 0,
                            "memory_source": "unavailable",
                        }
                    )
                    item.update(
                        observed, worker_session=session, zyx=rows[count]["shape"]
                    )
                    consume(rows[count], item)
                    count += 1
            code = worker.wait()
            log.join()
            if code or count != len(rows):
                message = "\n".join(tail)
                if (
                    code
                    and gpu
                    and re.search(
                        r"CUDA .*out of memory|CUDNN_STATUS_ALLOC_FAILED|CUBLAS_STATUS_ALLOC_FAILED|cudaErrorMemoryAllocation|cuBLAS .*failed with status 3\b",
                        tail[-1] if tail else "",
                        re.IGNORECASE,
                    )
                ):
                    raise CudaMemoryError(message)
                raise RuntimeError(
                    f"Native trace worker exited with {code} after {count}/{len(rows)} cubes\n{message}"
                )
        finally:
            if worker.poll() is None:
                worker.terminate()
                worker.wait()
            log.join()
