"""The batch sweep changes neither validation inputs nor their order."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fiber9.prepare import save_json, sha256
from fiber9q.model import TINY, Fiber9Q
from fiber9q.tracing import refine_batch as rb


def test_batch_ct_only(tmp_path, monkeypatch):
    monkeypatch.setattr(rb, "_SIDE", 12)
    monkeypatch.setattr(rb, "_HALO", 2)
    # A five-voxel acquisition fits an eight-voxel core. Its first tile
    # starts at -3 in the native partition. A long axis starts at -2.
    a = np.arange(5 * 5 * 10, dtype=np.uint8).reshape(5, 5, 10)
    path = tmp_path / "ct.npy"
    np.save(path, a)
    row = {
        "split": "validation",
        "scroll": "s1a",
        "voxel_size_um": 9,
        "shape": list(a.shape),
        "ct": "ct.npy",
        "ct_sha256": sha256(path),
    }
    b = np.pad(a, ((3, 4), (3, 4), (2, 0)), mode="reflect")
    expected = (b.astype(np.float32) - np.float32(b.mean())) / np.float32(b.std())
    assert torch.equal(rb._input(tmp_path, row), torch.from_numpy(expected).bfloat16())
    for key, value in (("scroll", "s3"), ("split", "test"), ("ct_sha256", "changed")):
        with pytest.raises(ValueError):
            rb._input(tmp_path, {**row, key: value})


@torch.inference_mode()
def test_physical_batch_and_grouped_indexing(monkeypatch):
    torch.manual_seed(812)
    m = (
        Fiber9Q({**TINY, "widths": [16, 32], "depths": [1, 1]})
        .eval()
        .to(memory_format=torch.channels_last_3d)
    )
    x = torch.randn(2, 1, 16, 16, 16).bfloat16()
    # Compare the inference interpreter against the training implementation.
    baseline = m(x.float())[:, :3].softmax(1)
    m.affines.bfloat16()
    whole = rb._presence(m, x)
    assert (whole - baseline).abs().mean() < 0.003
    solo = torch.stack(list(rb._maps(m, x, 1)))
    assert (whole - solo).abs().mean() < 0.003
    # Lower the limit so the same channel and complete-group slicing runs
    # on tiny CPU tensors. All calls retain both samples.
    monkeypatch.setattr(rb, "_LIMIT", 65536)
    batches = []
    handle = m.affines["stem"].register_forward_hook(
        lambda mod, inp, out: batches.append(inp[0].size(0))
    )
    sliced = rb._presence(m, x)
    handle.remove()
    assert batches == [2]
    assert (sliced - whole).abs().mean() < 0.003
    assert torch.allclose(sliced.sum(1), torch.ones_like(sliced[:, 0]), atol=1e-5)


def test_parity_includes_all_samples_and_preserves_first_tie():
    a = torch.tensor([[0.4, 0.2], [0.4, 0.4], [0.2, 0.4]])
    b = a.roll(1, dims=0)
    assert np.array_equal(rb._classes(a.numpy()), a.argmax(0).numpy())
    result = rb._parity([a, a], [a, b])
    assert result["presence_max_abs"] == pytest.approx(0.2)
    assert result["presence_mae"] == pytest.approx(0.05)
    assert result["class_disagreement"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        rb._parity([a], [b, b])
    with pytest.raises(ValueError):
        rb._parity([a], [torch.full_like(b, float("nan"))])


def test_real_batches_cuda_events(monkeypatch):
    observed = []

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            pass

        def elapsed_time(self, other):
            return 20.0

    monkeypatch.setattr(rb, "_presence", lambda _, x: observed.append(x.shape[0]))
    for key, v in [
        ("synchronize", None),
        ("reset_peak_memory_stats", None),
        ("max_memory_allocated", 2**30),
        ("max_memory_reserved", 2**31),
    ]:
        monkeypatch.setattr(torch.cuda, key, lambda n=v: n)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    inputs = torch.zeros(8, 1, 4, 4, 4)
    for batch in rb._BATCHES:
        observed.clear()
        r = rb._measure(None, inputs, batch)
        assert observed == [batch] * (1 + rb._REPEATS * 8 // batch)
        assert r["windows_s"] == batch * 50
        assert r["reserved_gib"] == 2 and r["allocated_gib"] == 1
    with pytest.raises(ValueError):
        rb._measure(None, inputs, 3)


def test_batch_resume_and_failure_scope(tmp_path):
    path = tmp_path / "batch.json"
    protocol = {"checkpoint": "x"}
    b1 = {"batch": 1, "status": "ok"}
    saved = {"protocol": protocol, "rows": [b1, {"batch": 8, "status": "oom"}]}
    save_json(path, {**saved, "sha256": rb.digest(saved)})
    assert rb._cached(path, protocol) == {1: b1}
    assert rb._cached(path, {"checkpoint": "y"}) == {}
    wrong = json.loads(path.read_text())
    wrong["rows"][0]["batch"] = 4
    save_json(path, wrong)
    assert rb._cached(path, protocol) == {}
    assert rb._unavailable(torch.cuda.OutOfMemoryError()) == "oom"
    assert rb._unavailable(RuntimeError("CUDNN_STATUS_NOT_SUPPORTED")) == "unsupported"
    assert rb._unavailable(RuntimeError("CUDA illegal memory access")) is None


def test_sweep_retries_only_incomplete_batches(tmp_path, monkeypatch):
    calls = []
    ids = [str(i) for i in range(8)]
    co = SimpleNamespace(
        splits={"validation": [{"id": i} for i in ids]}, fingerprint="cohort"
    )
    candidate = rb.Candidate("V2-006000", tmp_path, "pin", 6000, 0.9)
    monkeypatch.setattr(
        rb,
        "protocol",
        lambda *args: {"revision": "rev", "hardware": {}, "validation": ids},
    )
    monkeypatch.setattr(rb, "_load", lambda *args: "model")
    monkeypatch.setattr(rb, "_inputs", lambda *args: "inputs")
    monkeypatch.setattr(rb, "_maps", lambda *args: torch.full((8, 3, 4, 4, 4), 1 / 3))
    monkeypatch.setattr(rb.gc, "collect", lambda: None)

    def measure(model, inputs, batch):
        calls.append(batch)
        if batch == 4 and calls.count(4) == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return {
            "status": "ok",
            "batch": batch,
            "ms_per_window": 2.0,
            "windows_s": 500.0,
            "allocated_gib": 1.0,
            "reserved_gib": 2.0,
        }

    monkeypatch.setattr(rb, "_measure", measure)
    first = rb.benchmark(candidate, co, tmp_path)
    assert [r["status"] for r in first["rows"]] == ["ok", "ok", "oom", "ok"]
    second = rb.benchmark(candidate, co, tmp_path)
    assert [r["batch"] for r in second["rows"]] == [1, 2, 4, 8]
    assert all(r["status"] == "ok" for r in second["rows"])
    assert rb.benchmark(candidate, co, tmp_path) == second
    assert calls == [1, 2, 4, 8, 4]
