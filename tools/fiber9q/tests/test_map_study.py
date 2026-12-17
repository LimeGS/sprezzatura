"""Check complete matched jobs, paired tables, interrupted runs and source isolation."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from fiber9q.tracing import map_report
from fiber9q.tracing import map_study as study
from test_refinement import _cohort
from test_trace_run import missing

STEPS = {"b3_6000": 6000, "b3_10000": 10000, "v2": 6000, "qual": None}


def _bindings(root):
    return {
        k: {
            "kind": "qual" if k == "qual" else "fiber9q",
            "path": root / k,
            "checkpoint": study.run.digest(k),
            "pin": study.run.digest(k + "manifest"),
            "step": step,
        }
        for k, step in STEPS.items()
    }


def test_geometry_and_pairs(tmp_path):
    co = _cohort()
    spec = study.protocol(co, "cpu", _bindings(tmp_path))
    assert spec["windows_per_model"] == 22
    assert len(spec["validation"]) == 8
    assert tuple(study.MODELS) == tuple(STEPS)
    assert spec["schema"] == "fiber9q-map-study-2"
    assert spec["network_windows"] == 88
    assert spec["traces"] == 160
    assert spec["temperatures"] == [1.0, 0.75, 0.50, 0.35, 0.25]
    assert {k: w["step"] for k, w in spec["weights"].items()} == STEPS
    for issue in ("missing", "reversed", "same", "swapped_arch"):
        bindings = _bindings(tmp_path)
        if issue == "missing":
            del bindings["b3_6000"]
        elif issue == "reversed":
            bindings["b3_10000"], bindings["b3_6000"] = (
                bindings["b3_6000"],
                bindings["b3_10000"],
            )
        elif issue == "same":
            bindings["b3_10000"]["checkpoint"] = bindings["b3_6000"]["checkpoint"]
        else:
            bindings["qual"]["kind"] = "fiber9q"
        with pytest.raises(ValueError, match="checkpoint"):
            study.protocol(co, "cpu", bindings)
    co.splits["validation"][1]["split"] = "test"
    with pytest.raises(ValueError, match="S1A"):
        study.protocol(co, "cpu", _bindings(tmp_path))


def _record(row, size, halo):
    counts = row["counts"]
    v, h = counts["vertical"], counts["horizontal"]
    return {
        "id": row["id"],
        "windows": math.prod(math.ceil(d / (size - 2 * halo)) for d in row["shape"]),
        "side": size,
        "halo": halo,
        "zyx": row["shape"],
        "values": math.prod(row["shape"]) * 2,
        "network_s": 0.7,
        "warmup_s": 0.0,
        "pool_peak_bytes": None,
        "process_peak_bytes": None,
        "traces": [
            {
                "temperature_milli": t,
                "nodes_v": 8,
                "nodes_h": 9,
                "kinks": 1,
                "ridge_s": 0.1,
                "link_s": 0.2,
                "save_score_s": 0.3,
                "metrics": {
                    "pitch_um": 9,
                    "tolerance_voxels": 2,
                    "quadrature_max_voxels": 0.5,
                    "distance_cap_um": 36,
                    "excluded_ambiguous_runs": counts["instances"] - v - h,
                    "v": missing(v),
                    "h": missing(h),
                    "all": missing(v + h),
                },
            }
            for t in study.MILLI
        ],
    }


def test_strict_receipts():
    row = _cohort().splits["validation"][0]
    rec = _record(row, 256, 12)
    study.check_record(row, rec, "cpu")
    with pytest.raises(ValueError):
        study.check_record(row, rec, "cuda")
    for name, bad in (
        ("windows", 22),
        ("side", 264),
        ("halo", 16),
        ("traces", rec["traces"][:-1]),
    ):
        with pytest.raises(ValueError):
            study.check_record(row, {**rec, name: bad}, "cpu")
    rec["traces"][1]["metrics"]["v"]["truth_runs"] += 1
    with pytest.raises(ValueError):
        study.check_record(row, rec, "cpu")


def test_offline_resume(tmp_path, monkeypatch):
    co = _cohort()
    rows = co.splits["validation"]
    args = SimpleNamespace(
        device="cpu",
        base=tmp_path,
        out=tmp_path / "out",
        v2=tmp_path / "V2",
        b3=tmp_path / "B3",
        colab=False,
    )
    bindings = _bindings(tmp_path)
    monkeypatch.setattr(study.run, "data", lambda base: co)
    monkeypatch.setattr(study.map_inputs, "inputs", lambda *a: bindings)
    monkeypatch.setattr(study.run, "build", lambda *a: "true")
    monkeypatch.setattr(
        study.run, "prepare_cube", lambda c, r, p: p.mkdir(parents=True)
    )
    monkeypatch.setattr(
        study,
        "groups",
        lambda rows, tmp: [rows[:2], rows[2:]] if len(rows) > 2 else [rows],
    )
    calls = []

    def worker(cmd, items, consume):
        assert cmd[7:] == ["256", "sweep", "12"]
        calls.append((cmd[3].name, len(items)))
        assert cmd[5] == study.run.digest(cmd[3].name)
        for row, task in zip(items, json.loads(Path(cmd[6]).read_text()), strict=True):
            folder = Path(task["folder"])
            # Sparse files allow mmap shape checks without filling a 450³ volume.
            with (folder / "presence.f32").open("wb") as f:
                f.truncate(math.prod(row["shape"]) * 8)
            for t in study.MILLI:
                (folder / f"fibres-{t}.bin").write_bytes(b"SPZFIBR1")
            consume(row, _record(row, 256, 12))
            if cmd[2] == "qual":
                dest = next(args.out.glob("*/cubes/" + row["id"]))
                assert (dest / "receipt.json").is_file()

    def fake_render(row, stage, dest):
        assert all((stage / f"{m}.f32").is_file() for m in study.MODELS)
        for f in study.IMAGES:
            (dest / f).write_bytes(b"test")
        return {"z": 25}

    def analyze(row, stage, key):
        from test_refine_maps import _fixture

        folder = stage / key / "synthetic"
        folder.mkdir(parents=True, exist_ok=True)
        r, truth, p = _fixture(folder, [(1, 1, 1, 4), (2, 3, 4, 2)])
        p[0, 1, 1, 4] = 0.75
        p[1, 3, 4, 2] = 0.9
        maps = study.map_stats.measure(r, truth, p)
        maps["lattice"] = study.map_lattice.lattice(
            r, truth, p, [stage / f"fibres-{t}.bin" for t in study.MILLI]
        )
        maps["id"] = row["id"]
        prof = study.map_profiles.profiles(r, truth, p)
        return maps, prof

    def chart(dest, rows, stats, cube_rows):
        assert len(rows) == 20 and len(cube_rows) == 160
        for f in ("summary.png", "profiles.png", "shape.png"):
            (dest / f).write_bytes(b"chart")

    monkeypatch.setattr(study.context_worker, "profile_stream", worker)
    monkeypatch.setattr(study.map_images, "render", fake_render)
    monkeypatch.setattr(study, "analyze", analyze)
    monkeypatch.setattr(map_report.map_charts, "plot", chart)
    monkeypatch.setattr(map_report, "SUPPORT", 16)

    folder = study.compare(args)
    assert calls == [(model, n) for n in [2, 6] for model in STEPS]
    d = json.loads((folder / "results.json").read_text())
    assert len(d["rows"]) == 20 and len(d["cube_rows"]) == 160
    assert all(
        r["top10_exact"] == 1 and r["balanced_continuity"] == 0 for r in d["rows"]
    )
    assert len(d["paired"]) == (6 * 5 + 4 * 4) * 6
    assert all(
        {
            r["temperature"]
            for r in d["paired"]
            if r["model"] == "b3_6000" and r["reference"] == model
        }
        == set(d["protocol"]["temperatures"])
        for model in ("b3_10000", "v2", "qual")
    )
    assert (folder / "b3_delta.png").is_file()
    assert len(list(folder.glob("cubes/*/*.bin"))) == 160
    assert (
        len({(r["cube"], r["model"], r["temperature"]) for r in d["cube_rows"]}) == 160
    )
    assert d["rows"][0]["nodes"] == 8 * 17
    assert d["rows"][0]["network_map_s"] == pytest.approx(0.7 * 8)
    assert study.compare(args) == folder and len(calls) == 8
    (folder / "cubes" / rows[0]["id"] / "maps.png").write_bytes(b"corrupt")
    study.compare(args)
    assert calls[8:] == [(model, 1) for model in STEPS]
    assert not args.v2.exists() and not args.b3.exists()


def test_block_training_paths(tmp_path):
    args = SimpleNamespace(
        device="cpu",
        base=tmp_path,
        out=tmp_path / "V2" / "results",
        v2=tmp_path / "V2",
        b3=tmp_path / "B3",
        colab=False,
    )
    with pytest.raises(ValueError, match="training"):
        study.compare(args)


def test_missing_process_peak():
    a = {"worker_session": "a", "pool_peak_bytes": 200, "process_peak_bytes": 310}
    b = {"worker_session": "b", "pool_peak_bytes": 250, "process_peak_bytes": None}
    assert map_report._memory([a, b]) == {
        "worker_sessions": 2,
        "sampled_sessions": 1,
        "pool_peak_bytes": 250,
        "process_peak_bytes": None,
    }
    assert (
        map_report._memory([a, b, {**b, "process_peak_bytes": 440}])[
            "process_peak_bytes"
        ]
        == 440
    )


def test_scratch_budget(monkeypatch, tmp_path):
    # One CT and four uncompressed two-channel FP32 volumes exceed 32 B/voxel.
    large = _cohort().splits["validation"][-1]
    monkeypatch.setattr(
        study.shutil,
        "disk_usage",
        lambda _: SimpleNamespace(free=(1 << 30) + 32 * 450**3),
    )
    with pytest.raises(OSError):
        list(study.groups([large], tmp_path))
    monkeypatch.setattr(
        study.shutil, "disk_usage", lambda _: SimpleNamespace(free=5 << 30)
    )
    assert list(study.groups([large, large], tmp_path)) == [[large], [large]]
