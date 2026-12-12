import json

from studio_worker.telemetry import ResourceSampler


def test_proc_sampling_is_scoped_to_process_group_and_unsupported_is_explicit(tmp_path):
    proc = tmp_path / "proc"
    proc.mkdir()
    for pid, group in [(101, 101), (102, 101), (999, 999)]:
        folder = proc / str(pid)
        folder.mkdir()
        fields = ["S", "1", str(group)] + ["0"] * 19
        fields[11] = "100"
        fields[12] = "50"
        fields[19] = "123"
        fields[21] = "10"
        (folder / "stat").write_text(f"{pid} (solver with spaces) " + " ".join(fields))
        (folder / "io").write_text("read_bytes: 200\nwrite_bytes: 300\n")
    sampler = ResourceSampler(dict(pid=101, pgid=101, start_token="proc-start=123"), tmp_path, proc_root=proc)
    result = sampler.sample()
    assert result["process_count"] == 2
    assert result["read_bytes"] == 400
    assert result["write_bytes"] == 600
    assert result["rss_bytes"] > 0
    assert result["disk_free_bytes"] > 0
    assert result["scope"] == "process-group"
    assert result["gpu_metrics_available"] is False
    assert json.dumps(result, allow_nan=False)
    (proc / "101/stat").write_text("malformed")
    result = sampler.sample()
    assert "rss_bytes" not in result
    assert result["process_metrics_available"] is False


def test_unsupported_process_metrics_do_not_break_disk_sampling(tmp_path):
    sampler = ResourceSampler(dict(pid=123, pgid=123), tmp_path, proc_root=tmp_path / "missing")
    result = sampler.sample()
    assert result["process_metrics_available"] is False
    assert result["disk_free_bytes"] > 0


def test_blocked_sampler_cannot_block_heartbeats_or_stop_response(tmp_path, monkeypatch):
    import signal
    import threading
    from types import SimpleNamespace

    from studio_worker import main, telemetry

    blocked = threading.Event()
    release = threading.Event()
    heartbeat = threading.Event()
    exited = threading.Event()

    def sample(self):
        blocked.set()
        release.wait(5)
        return {}

    class Running:
        process = SimpleNamespace(poll=lambda: 0 if exited.is_set() else None)

        def identity(self):
            return {"pid": 123}

        def signal_group(self, sig):
            assert sig == signal.SIGKILL
            exited.set()

        def wait(self, timeout):
            return -signal.SIGKILL

    class Client:
        def post(self, *args, **kwargs):
            heartbeat.set()
            return SimpleNamespace(status_code=200, json=lambda: {"force_kill": True})

    monkeypatch.setattr(telemetry.ResourceSampler, "sample", sample)
    monkeypatch.setattr(main, "launch", lambda **kwargs: Running())
    result = {}
    thread = threading.Thread(
        target=lambda: result.update(
            main.execute(
                Client(),
                SimpleNamespace(heartbeat=0.01),
                {"attempt_id": "blocked-sample", "workspace": str(tmp_path), "argv": ["test"]},
            )
        ),
        daemon=True,
    )
    try:
        thread.start()
        assert blocked.wait(1)
        assert heartbeat.wait(1), "Optional resource sampling blocked the heartbeat/action channel"
        thread.join(2)
        assert not thread.is_alive()
        assert result["killed"] is True
    finally:
        release.set()
        exited.set()
        thread.join(6)


def test_container_sampling_follows_the_container_cgroup(tmp_path):
    proc = tmp_path / "proc"
    for pid, group, cgroup in [
        (201, 201, "0::/docker/abc\n"),
        (205, 205, "0::/docker/abc\n"),
        (300, 300, "0::/user\n"),
    ]:
        folder = proc / str(pid)
        folder.mkdir(parents=True)
        fields = ["S", "1", str(group)] + ["0"] * 19
        fields[19] = "77"
        fields[21] = "4"
        (folder / "stat").write_text(f"{pid} (python) " + " ".join(fields))
        (folder / "cgroup").write_text(cgroup)
    sampler = ResourceSampler(
        dict(pid=201, pgid=-1, start_token="proc-start=77", cgroup="0::/docker/abc\n"), tmp_path, proc_root=proc
    )
    result = sampler.sample()
    assert result["scope"] == "container"
    assert result["process_count"] == 2
