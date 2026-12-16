"""Exercise the Colab entry point with the S1A geometry and simulated CUDA results."""

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fiber9q.tracing import context_worker, contexts, run
from test_trace_run import missing


@pytest.mark.parametrize("oom", [None, "Qual-V2@192"])
def test_context_matrix(tmp_path, monkeypatch, capsys, oom):
    steps = [3500, 5000, 2500]
    models = [
        run.Candidate(f"V2-{s:06d}", tmp_path, run.digest(s), s, 0.5) for s in steps
    ]
    rows = []
    for i in range(8):
        v, h, u = (134, 148, 6) if i < 7 else (141, 150, 5)
        rows.append(
            {
                "id": str(i),
                "shape": [225 if i < 6 else 450] * 3,
                "counts": {"vertical": v, "horizontal": h, "instances": v + h + u},
            }
        )
    cohort = SimpleNamespace(splits={"validation": rows}, fingerprint="S1A")
    selection = {"source": "traces", "steps": steps, "fallback": None, "path": "prior"}
    (tmp_path / "last.json").write_text("{}")

    def select(c, root, previous, source, top):
        assert (c, root, previous, source, top) == (
            cohort,
            tmp_path,
            tmp_path / "prior",
            "auto",
            3,
        )
        return models, selection

    def build(folder, gpu, arch):
        folder.mkdir(parents=True, exist_ok=True)
        return "true"

    calls = []

    def stream(cmd, missing_rows, consume):
        side = int(cmd[-2])
        label = next((m.label for m in models if m.sha256 == cmd[5]), "Qual-V2")
        name = f"{label}@{side}"
        calls.append(name)
        if name == oom:
            raise context_worker.CudaMemoryError("allocation failed")
        for i, (row, job) in enumerate(
            zip(missing_rows, json.loads(cmd[-3].read_text()), strict=True)
        ):
            n = row["counts"]
            v, h = n["vertical"], n["horizontal"]
            (Path(job["folder"]) / "fibres.bin").write_bytes(b"SPZFIBR1")
            windows = contexts.window_count([row], side)
            consume(
                row,
                {
                    "id": row["id"],
                    "windows": windows,
                    "zyx": row["shape"],
                    "side": side,
                    "metrics": {
                        "pitch_um": 9,
                        "tolerance_voxels": 2,
                        "quadrature_max_voxels": 0.5,
                        "distance_cap_um": 36,
                        "excluded_ambiguous_runs": n["instances"] - v - h,
                        "v": missing(v),
                        "h": missing(h),
                        "all": missing(v + h),
                    },
                    "window_ms": [1.0] * windows,
                    "predict_ridge_s": 1,
                    "network_s": 0.5,
                    "link_s": 1,
                    "save_score_s": 1,
                    "warmup_s": int(i == 0),
                    "pool_peak_bytes": side << 24,
                    "memory_samples": 0,
                    "memory_source": "unavailable",
                    "process_peak_bytes": None,
                    "worker_session": name,
                },
            )

    monkeypatch.setattr(run, "build", build)
    monkeypatch.setattr(run, "data", lambda base: cohort)
    monkeypatch.setattr(run, "prepare_cube", lambda c, r, p: p.mkdir(parents=True))
    monkeypatch.setattr(
        run, "export_candidate", lambda c, co, folder, side: ("weights", "pin")
    )
    monkeypatch.setattr(context_worker, "profile_stream", stream)
    monkeypatch.setattr(contexts, "select_context", select)
    monkeypatch.setattr(contexts, "qual_checkpoint", lambda *a: tmp_path / "qual")
    monkeypatch.setattr(contexts.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        contexts,
        "protocol",
        lambda *a: {
            "hardware": {"device": "cuda"},
            "validation": [r["id"] for r in rows],
        },
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "contexts",
            "--v2",
            str(tmp_path),
            "--base",
            str(tmp_path),
            "--previous",
            str(tmp_path / "prior"),
            "--out",
            str(tmp_path / "out"),
        ],
    )
    contexts.main()
    output = capsys.readouterr().out
    folder = Path(output.split("FIBER9Q_RESULT ")[-1].strip())
    jobs = json.loads((folder / "plan.json").read_text())["jobs"]
    assert len(calls) == len(jobs) == 14
    assert set(calls) == {
        f"{m.label}@{side}" for m in models for side in (96, 128, 160, 192)
    } | {"Qual-V2@128", "Qual-V2@192"}
    assert sum(j["windows"] for j in jobs) == 6808
    state = json.loads((folder / "state.json").read_text())
    assert list(state["failures"]) == ([] if oom is None else [oom])
    results = json.loads((folder / "results.json").read_text())
    assert sorted(state["completed"]) == sorted(results["models"])
    assert len(state["completed"]) == 14 - int(oom is not None)
    assert len(
        list(csv.DictReader((folder / "cubes.csv").read_text().splitlines()))
    ) == 8 * len(state["completed"])
    assert results["vs_128"]["V2-003500@192"]["pool_delta_gib"] == 1
    calls.clear()
    contexts.main()
    assert calls == list(state["failures"])
