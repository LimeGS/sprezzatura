"""Best-effort process-group samples. Monitoring must never control execution."""

from __future__ import annotations

import itertools
import math
import os
import shutil
import subprocess
import time
from pathlib import Path


class ResourceSampler:
    def __init__(self, identity: dict, workspace: Path, *, proc_root: Path = Path("/proc")):
        self.identity, self.workspace, self.proc = identity, workspace, proc_root
        self.previous: tuple[float, float] | None = None
        self.gpu_at = 0.0
        self.gpu: dict = {}

    def sample(self) -> dict:
        now = time.time()
        cgroup = self.identity.get("cgroup")
        result = dict(
            sampled_at=now,
            scope="container" if cgroup else "process-group",
            process_metrics_available=False,
            gpu_metrics_available=False,
        )
        try:
            disk = shutil.disk_usage(self.workspace)
            result.update(disk_free_bytes=disk.free, disk_total_bytes=disk.total)
        except OSError:
            pass
        pids = set()
        try:
            root = self.proc / str(self.identity["pid"])
            fields = (root / "stat").read_text().rsplit(")", 1)[1].split()
            if self.identity.get("start_token") != f"proc-start={fields[19]}":
                return result
            ticks = os.sysconf("SC_CLK_TCK")
            page = os.sysconf("SC_PAGE_SIZE")
            cpu = rss = reads = writes = 0
            with os.scandir(self.proc) as entries:
                for entry in itertools.islice(entries, 16384):
                    if not entry.name.isdigit():
                        continue
                    try:
                        folder = self.proc / entry.name
                        row = (folder / "stat").read_text().rsplit(")", 1)[1].split()
                        if cgroup:
                            if (folder / "cgroup").read_text() != cgroup:
                                continue
                        elif int(row[2]) != self.identity["pgid"]:
                            continue
                        pids.add(int(entry.name))
                        cpu += (int(row[11]) + int(row[12])) / ticks
                        rss += int(row[21]) * page
                        try:
                            io = dict(line.split(":", 1) for line in (folder / "io").read_text().splitlines())
                            reads += int(io.get("read_bytes", 0))
                            writes += int(io.get("write_bytes", 0))
                        except (OSError, ValueError):
                            pass
                    except (OSError, ValueError, IndexError):
                        continue
            result.update(
                process_metrics_available=True,
                process_count=len(pids),
                cpu_seconds=cpu,
                rss_bytes=rss,
                read_bytes=reads,
                write_bytes=writes,
            )
            clock = time.monotonic()
            if self.previous and clock > self.previous[0] and cpu >= self.previous[1]:
                result["cpu_percent"] = 100 * (cpu - self.previous[1]) / (clock - self.previous[0])
            self.previous = clock, cpu
        except (OSError, ValueError, KeyError, IndexError):
            return result
        if self.proc == Path("/proc") and now - self.gpu_at >= 30:
            self.gpu_at = now
            self.gpu = {}
            if shutil.which("nvidia-smi"):
                try:
                    apps = subprocess.run(
                        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                        capture_output=True,
                        text=True,
                        timeout=1,
                    )
                    memory = sum(
                        float(parts[1])
                        for line in apps.stdout.splitlines()
                        if len(parts := line.split(",")) == 2 and int(parts[0]) in pids
                    )
                    if apps.returncode == 0:
                        self.gpu["gpu_memory_bytes"] = memory * (1 << 20)
                    devices = subprocess.run(
                        ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                        capture_output=True,
                        text=True,
                        timeout=1,
                    )
                    if devices.returncode == 0 and devices.stdout.strip():
                        self.gpu["host_gpu_max_utilization_percent"] = max(
                            float(n) for n in devices.stdout.splitlines()
                        )
                except (OSError, ValueError, subprocess.SubprocessError):
                    pass
        result.update(self.gpu)
        result["gpu_metrics_available"] = any(math.isfinite(value) for value in self.gpu.values())
        return {key: value for key, value in result.items() if not isinstance(value, float) or math.isfinite(value)}
