"""Run the entire two-stage study with lightweight workers, including restarts."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fiber9q.tracing import diag_worker as w
from fiber9q.tracing import diagnostic as d
from test_diag_plan import cohort
from test_map_study import _bindings, _record


def test_pipeline(tmp_path, monkeypatch):
    co = cohort()
    args = SimpleNamespace(
        base=tmp_path,
        out=tmp_path / "bench",
        v2=tmp_path / "v2",
        b3=tmp_path / "b3",
        device="cpu",
        colab=False,
    )
    count = {"calibration": 0, "validation": 0, "net": 0}

    def stream(cmd, rows, consume):
        replay = cmd[2] == "replay"
        for row, j in zip(
            rows, json.loads(Path(cmd[3 if replay else 6]).read_text()), strict=True
        ):
            s = Path(j["folder"])
            rec = _record(row, 256, 12)
            controls = rec.pop("traces")[0]
            if replay:
                assert Path(j["tiles"]).is_file()
                assert "qual" not in j["id"] or row["split"] == "validation"
                if row["split"] == "validation":
                    assert list(args.out.glob("*/selection.json"))
                count[row["split"]] += 1
                if count["calibration"] == 32:
                    raise RuntimeError("simulated power loss")
                Path(j["output"]).write_bytes(b"SPZFIBR1")
                rec.update(controls, id=j["id"], threshold_milli=j["threshold_milli"])
                rec["temperature_milli"] = j["temperature_milli"]
                if j["id"] == "E4_prob-T1250-H150":
                    for k in ("all", "v", "h"):
                        m = rec["metrics"][k]
                        m["matched_length_um"] = m["longest_length_um"] = (
                            m["truth_length_um"] / 2
                        )
            else:
                assert cmd[8] == "cache" and cmd[7] == "256" and cmd[9] == "12"
                count["net"] += 1
                for f, n in (
                    ("tiles", rec["windows"] * 2 * 256**3),
                    ("presence", rec["values"]),
                ):
                    with (s / (f + ".f32")).open("wb") as file:
                        file.truncate(4 * n)
            consume(row, rec)

    def render(row, stage, dest, paths, finalists, traces, settings):
        assert len(paths) == 22 and len(traces) == 22
        assert all(v.exists() for v in [*traces.values(), *paths.values()])
        assert settings["E4_prob"] == {"temperature": 1.25, "threshold": 0.15}
        assert finalists["overall"] == "E4_prob"
        for name in d.diag_images.FIGURES:
            (dest / name).write_bytes(b"img")
        return {}

    class Mixer:
        def __init__(self, *args):
            pass

        def write(self, w, m, t, v):
            t.touch()
            v.touch()

    monkeypatch.setattr(w, "Mixer", Mixer)
    monkeypatch.setattr(w, "check_space", lambda *args: None)
    monkeypatch.setattr(d.run, "data", lambda _: co)
    monkeypatch.setattr(d.map_inputs, "inputs", lambda *_: _bindings(tmp_path))
    monkeypatch.setattr(d, "build", lambda *_: "fixture")
    monkeypatch.setattr(d.run, "verify_traces", lambda *_: None)
    for k in ("prepare_cube", "prepare_calibration"):
        monkeypatch.setattr(d.run, k, lambda co, r, s: s.mkdir(exist_ok=True))
    monkeypatch.setattr(w.context_worker, "profile_stream", stream)
    monkeypatch.setattr(d.diag_images, "render", render)
    for module, n in ((d.diag_maps, 22), (d.diag_geometry, 7)):

        def measure(row, truth, paths, n=n):
            assert len(paths) == n
            return {"cube": row["id"]}

        monkeypatch.setattr(module, "measure", measure)
        monkeypatch.setattr(module, "aggregate", lambda _: {})
        monkeypatch.setattr(module, "plot", lambda *_: None)
    monkeypatch.setattr(d.diag_report.diag_charts, "plot", lambda *_: None)
    with pytest.raises(RuntimeError, match="power loss"):
        d.compare(args)
    assert len(list(args.out.glob("*/calibration/*/*.json"))) == 1
    assert not list(args.out.glob("*/selection.json"))
    root = d.compare(args)
    result = json.loads((root / "results.json").read_text())
    assert len(result["validation"]) == 43 and len(result["cube_rows"]) == 344
    assert result["selection"]["finalists"]["overall"] == "E4_prob"
    assert count == {"calibration": 1768, "validation": 184, "net": 44}
    assert len(list(root.glob("cubes/*/*.bin"))) == 184
    assert d.compare(args) == root and count["net"] == 44
    next(root.glob("cubes/*/*.bin")).write_bytes(b"broken")
    assert d.compare(args) == root and count["net"] == 48 and count["validation"] == 207
    next(root.glob("calibration/*/*.json")).write_text("broken")
    assert (
        d.compare(args) == root
        and count["calibration"] == 1796
        and count["validation"] == 207
    )
    args.out = args.v2 / "bad"
    with pytest.raises(ValueError):
        d.compare(args)
