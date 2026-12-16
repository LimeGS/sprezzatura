"""Check isolated profiling and per-context receipt reuse without a CUDA device."""

import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from fiber9q.tracing import context_worker as worker
from fiber9q.tracing import run
from test_trace_run import missing


def executable(tmp_path, body):
    exe = tmp_path / "worker"
    exe.write_text(f"#!{sys.executable}\nimport sys\n{body}\n")
    exe.chmod(0o700)
    return exe


@pytest.mark.parametrize(
    "device, message, oom",
    [
        ("cuda", "trace: CUDA allocate device memory: out of memory", True),
        ("cuda", "trace: cuDNN start: CUDNN_STATUS_ALLOC_FAILED", True),
        ("cuda", "trace: cuBLAS start failed with status 3", True),
        ("cuda", "trace: cuBLAS start failed with status 30", False),
        ("cuda", "trace: CUDA illegal memory access", False),
        ("cuda", "trace: host out of memory", False),
        ("cuda", "CUDA out of memory\ntrace: invalid checksum", False),
        ("cpu", "trace: CUDA allocate device memory: out of memory", False),
    ],
)
def test_only_cuda_allocation_failures_are_skippable(
    tmp_path, monkeypatch, device, message, oom
):
    exe = executable(tmp_path, f"print({message!r}, file=sys.stderr)\nsys.exit(4)")
    monkeypatch.setattr(worker, "ProcessMemory", lambda pid: nullcontext())
    with pytest.raises(RuntimeError, match=message) as exc:
        worker.profile_stream([exe, device], [{"shape": [225] * 3}], None)
    assert isinstance(exc.value, worker.CudaMemoryError) is oom


@pytest.mark.parametrize(
    "body, error, match",
    [
        ("pass", RuntimeError, "0/1"),
        ("print('{}')\nsys.exit(7)", RuntimeError, "exited with 7"),
        ("print('{}')\nprint('{}')", ValueError, "extra cube"),
        ("print('{')", json.JSONDecodeError, None),
    ],
)
def test_worker_must_finish_exactly_once_per_cube(tmp_path, body, error, match):
    exe = executable(tmp_path, body)
    with pytest.raises(error, match=match):
        worker.profile_stream([exe, "cpu"], [{"shape": [225] * 3}], lambda *_: None)


def test_process_memory_is_bound_to_a_worker_session(tmp_path, monkeypatch):
    exe = executable(tmp_path, "print('{}')\nprint('{}')")
    seen = []

    def watch(pid):
        assert pid > 0
        peak = iter([1024, 2048])
        return nullcontext(
            SimpleNamespace(snapshot=lambda: {"process_peak_bytes": next(peak)})
        )

    monkeypatch.setattr(worker, "ProcessMemory", watch)
    rows = [{"shape": [n] * 3} for n in (225, 448)]
    for _ in range(2):
        worker.profile_stream([exe, "cuda"], rows, lambda row, rec: seen.append(rec))
    assert [x["process_peak_bytes"] for x in seen] == [1024, 2048] * 2
    assert [x["zyx"] for x in seen] == [r["shape"] for r in rows] * 2
    a, b, c, d = (x["worker_session"] for x in seen)
    assert a == b != c == d


def test_profile_evaluation_and_context_specific_resume(tmp_path, monkeypatch):
    local, drive = tmp_path / "local", tmp_path / "drive"
    rows = []
    metrics = {}
    for name, v, h, ambiguous in (("a", 500, 500, 10), ("b", 579, 686, 37)):
        rows.append(
            {
                "id": name,
                "shape": [225] * 3,
                "counts": {
                    "vertical": v,
                    "horizontal": h,
                    "instances": v + h + ambiguous,
                },
            }
        )
        metrics[name] = {
            "pitch_um": 9,
            "tolerance_voxels": 2,
            "quadrature_max_voxels": 0.5,
            "distance_cap_um": 36,
            "excluded_ambiguous_runs": ambiguous,
            "v": missing(v),
            "h": missing(h),
            "all": missing(v + h),
        }
    cohort = SimpleNamespace(splits={"validation": rows})
    spec = {"hardware": {"device": "cpu"}}
    calls = []

    def export(candidate, data, dest, side):
        calls.append(side)
        return "manifest", "pin"

    monkeypatch.setattr(run, "prepare_cube", lambda c, r, p: p.mkdir(parents=True))
    monkeypatch.setattr(run, "export_candidate", export)
    (tmp_path / "scores.json").write_text(json.dumps(metrics))
    exe = executable(
        tmp_path,
        """
import json, math
from pathlib import Path
_, device, kind, path, pin, sha, jobs, side, mode = sys.argv
assert mode == "profile" and device == "cpu"
assert kind == ("qual" if pin != "pin" else "fiber9q")
scores = json.loads(Path(__file__).with_name("scores.json").read_text())
side = int(side)
for i, job in enumerate(json.loads(Path(jobs).read_text())):
    n = math.prod(math.ceil(d / (side - 32)) for d in job["zyx"])
    Path(job["folder"], "fibres.bin").write_bytes(b"SPZFIBR1")
    print(json.dumps(dict(id=job["id"], metrics=scores[job["id"]], side=side,
          windows=n, window_ms=[1] * n, network_s=n/1000, predict_ridge_s=1,
          link_s=2, save_score_s=3, warmup_s=int(i == 0), pool_peak_bytes=None)))
""",
    )

    def evaluate(side, label="V2-003500"):
        candidate = run.Candidate(label, tmp_path, run.digest(label), 3500, None)
        return run.evaluate(
            exe, spec, cohort, local, drive, candidate, profile_side=side
        )

    by_side = {n: evaluate(n) for n in (96, 128, 160, 192)}
    assert calls == [96, 128, 160, 192]
    assert len({r["folder"] for r in by_side.values()}) == 4
    for side, result in by_side.items():
        assert evaluate(side) == result
        assert result["identity"]["side"] == side
        perf = result["performance"]
        assert perf["windows"] == {96: 128, 128: 54, 160: 16, 192: 16}[side]
        assert perf["trace_s"] == 6 and perf["warmup_s"] == 1
        assert perf["process_peak_bytes"] is None and perf["worker_sessions"] == 1
    assert evaluate(192, "Qual-V2")["folder"] != by_side[192]["folder"]
    assert calls == [96, 128, 160, 192]

    # 160 and 192 have identical grids here. A valid receipt for one cannot
    # satisfy the other, even with the same checkpoint and identical curves.
    receipt = drive / by_side[192]["folder"] / "a" / "receipt.json"
    receipt.write_bytes(
        (drive / by_side[160]["folder"] / "a" / "receipt.json").read_bytes()
    )
    resumed = evaluate(192)
    assert resumed["performance"]["worker_sessions"] == 2
    assert resumed["cubes"][0]["side"] == 192
    assert resumed["cubes"][1] == by_side[192]["cubes"][1]
    assert calls[-1] == 192 and len(calls) == 5

    # Check telemetry independently of envelope checksum verification.
    doc = json.loads(receipt.read_text())
    doc.pop("sha256")
    doc["result"]["window_ms"][0] = -1
    receipt.write_text(json.dumps({**doc, "sha256": run.digest(doc)}))
    repaired = evaluate(192)
    assert repaired["cubes"][0]["window_ms"][0] == 1
    assert evaluate(192) == repaired
    assert evaluate(160) == by_side[160]
    assert calls[-1] == 192 and len(calls) == 6
