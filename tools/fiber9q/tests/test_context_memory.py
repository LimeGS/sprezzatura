"""Exercise the process sampler on a machine without a GPU."""

import ctypes
import os
import threading

import pytest
from fiber9q.tracing import context_memory as cm


class Driver:
    def __init__(self, rows):
        self.rows = rows
        self.closed = 0

    def nvmlInit_v2(self):
        return 0

    def nvmlShutdown(self):
        self.closed += 1
        return 0

    def nvmlDeviceGetCount_v2(self, count):
        count._obj.value = len(self.rows)
        return 0

    def nvmlDeviceGetHandleByIndex_v2(self, index, handle):
        handle._obj.value = index + 1
        return 0

    def nvmlDeviceGetComputeRunningProcesses_v3(self, device, count, out):
        rows = self.rows[device.value - 1]
        capacity = count._obj.value
        count._obj.value = len(rows)
        if capacity < len(rows):
            return 7
        for item, (pid, usage) in zip(out, rows):
            item.pid, item.usedGpuMemory = pid, usage
        return 0


@pytest.mark.parametrize(
    ("devices", "expected"),
    [
        ([[(5, 5000)], [(42, 1000), (6, 9000)]], 1000),
        ([[(5, 5000)]], None),
        ([[(42, 2**64 - 1)]], None),
        ([[(42, 0)]], None),
        ([[(42, 10)], [(42, 100)]], None),
        ([[(i + 100, 50) for i in range(150)] + [(42, 4096)]], 4096),
    ],
)
def test_native_query_uses_only_the_workers_pid(monkeypatch, devices, expected):
    # NVML process info v2 on Linux x86_64.
    assert ctypes.sizeof(cm._Process) == 24
    driver = Driver(devices)
    monkeypatch.setattr(cm.ctypes, "CDLL", lambda _: driver)
    with cm._query() as sample:
        assert sample(42) == expected
    assert driver.closed == 1


def test_pid_namespace_never_guesses_inner_pid(tmp_path):
    status = tmp_path / "status"
    status.write_text("Pid:\t210\nNSpid:\t210\t32\t1\n")
    assert cm._outer_pid(status, 210) == 210
    assert cm._outer_pid(status, 1) is None


def test_background_sampling_tracks_peak_and_preserves_errors(monkeypatch):
    from contextlib import contextmanager

    ready = threading.Event()
    closed = threading.Event()

    @contextmanager
    def mock_query():
        values = iter([None, 55, 123, 10])

        def sample(pid):
            assert pid == os.getpid()
            value = next(values, None)
            if value == 10:
                ready.set()
            return value

        try:
            yield sample
        finally:
            closed.set()

    monkeypatch.setattr(cm, "_query", mock_query)
    with (
        pytest.raises(RuntimeError, match="worker failed"),
        cm.ProcessMemory(os.getpid()) as memory,
    ):
        assert ready.wait(2)
        assert memory.snapshot()["process_peak_bytes"] == 123
        raise RuntimeError("worker failed")
    assert closed.wait(1)
    assert memory.snapshot() == {
        "process_peak_bytes": 123,
        "memory_samples": 3,
        "memory_source": "nvml",
    }


def test_missing_driver_is_not_an_error(monkeypatch):
    called = threading.Event()

    def missing(_):
        called.set()
        raise OSError("no driver")

    monkeypatch.setattr(cm.ctypes, "CDLL", missing)
    with cm.ProcessMemory(os.getpid()) as memory:
        assert called.wait(2)
    assert memory.snapshot() == {
        "process_peak_bytes": None,
        "memory_samples": 0,
        "memory_source": "unavailable",
    }
