"""Optional NVML observations for one native worker, including its CUDA context.

The sampled maximum is a lower bound. Driver or namespace restrictions can
hide a process. In that case the native pool counter remains independent.
"""

import ctypes
import threading
from contextlib import contextmanager
from pathlib import Path


class _Process(ctypes.Structure):
    # nvmlProcessInfo_t for nvmlDeviceGetComputeRunningProcesses_v3.
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


def _outer_pid(status: Path, pid: int) -> int | None:
    # Only trust the outermost PID visible in this procfs mount. A nested
    # PID may identify another GPU user in a different namespace.
    for line in status.read_text(errors="replace").splitlines():
        if line.startswith("NSpid:"):
            return pid if line.split()[1:2] == [str(pid)] else None
    return pid


@contextmanager
def _query():
    driver = ctypes.CDLL("libnvidia-ml.so.1")
    shutdown = driver.nvmlShutdown
    processes = driver.nvmlDeviceGetComputeRunningProcesses_v3
    if driver.nvmlInit_v2():
        raise OSError("NVML unavailable")
    try:
        count = ctypes.c_uint()
        if driver.nvmlDeviceGetCount_v2(ctypes.byref(count)):
            raise OSError("NVML cannot enumerate devices")
        devices = []
        for index in range(count.value):
            handle = ctypes.c_void_p()
            if not driver.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle)):
                devices.append(handle)
        if not devices:
            raise OSError("NVML cannot access any devices")
        rows = (_Process * 16)()

        def sample(pid):
            nonlocal rows
            found = None
            for handle in devices:
                size = ctypes.c_uint(len(rows))
                rc = processes(handle, ctypes.byref(size), rows)
                if rc == 7 and len(rows) < size.value <= 65536:
                    # NVML_ERROR_INSUFFICIENT_SIZE. Allow for new processes.
                    rows = (_Process * (size.value + 8))()
                    size.value = len(rows)
                    rc = processes(handle, ctypes.byref(size), rows)
                if rc:
                    continue
                for i in range(size.value):
                    if rows[i].pid != pid:
                        continue
                    value = rows[i].usedGpuMemory
                    # This benchmark binds the native worker to one GPU.
                    if found is not None or value in (0, 2**64 - 1):
                        return None
                    found = value
            return found

        yield sample
    finally:
        shutdown()


class ProcessMemory:
    """Track the peak of worker VRAM samples, with 25 ms between polls."""

    def __init__(self, pid: int):
        if type(pid) is not int or pid <= 0:
            raise ValueError("expected a positive subprocess PID")
        self._pid = pid
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._peak = None
        self._samples = 0
        self._thread = threading.Thread(target=self._poll, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=0.25)

    def _poll(self):
        try:
            status = Path(f"/proc/{self._pid}/status")
            inode = status.stat().st_ino
            pid = _outer_pid(status, self._pid)
            if pid is None:
                return
            with _query() as sample:
                while not self._stop.is_set():
                    value = sample(pid)
                    if status.stat().st_ino != inode:
                        return  # PID was reused.
                    if value is not None:
                        with self._lock:
                            self._peak = max(value, self._peak or 0)
                            self._samples += 1
                    self._stop.wait(0.025)
        except (OSError, AttributeError, ctypes.ArgumentError):
            # Missing process, inaccessible driver, or unsupported NVML ABI.
            return

    def snapshot(self):
        """Take a non-blocking sample summary for a cube receipt."""
        with self._lock:
            return {
                "process_peak_bytes": self._peak,
                "memory_samples": self._samples,
                "memory_source": "nvml" if self._samples else "unavailable",
            }
