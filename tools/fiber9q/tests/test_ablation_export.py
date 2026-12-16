"""Check that trace-only contexts preserve the pinned model and training limits."""

import json

import pytest
from fiber9q.export import bundle, sha, write_json
from fiber9q.model import DEFAULT, Fiber9Q
from fiber9q.tracing import trace_ckpts
from fiber9q.tracing.ablation_export import export_ablation


@pytest.fixture
def candidate(tmp_path):
    return trace_ckpts.Candidate("V2-006000", tmp_path / "step.pt", "a" * 64, 6000, 0.8)


def test_reuse_one_bf16_export(tmp_path, candidate, monkeypatch):
    model, cohort = Fiber9Q(), object()
    calls = []

    def export(c, data, folder, side):
        assert (c, data, folder, side) == (
            candidate,
            cohort,
            tmp_path / "source192",
            192,
        )
        calls.append(side)
        return bundle(folder, model, c.sha256, {}, side)

    monkeypatch.setattr(trace_ckpts, "export_candidate", export)
    monkeypatch.delenv("SPREZZATURA_NN_POINTWISE", raising=False)
    folder = tmp_path / "source192"
    source = folder / "manifest.json"
    pins = set()
    for n in (192, 224, 256, 264, 288, 320, 384):
        path, pin = export_ablation(candidate, cohort, tmp_path, n)
        assert pin == sha(path) and pin not in pins
        pins.add(pin)
        assert path.parent == folder and path != source
        original = json.loads(source.read_text())
        assert original["side"] == 192
        assert json.loads(path.read_text()) == {**original, "side": n}
    assert calls == [192]
    with pytest.raises(ValueError, match="side"):
        model.check_side(224)
    monkeypatch.setenv("SPREZZATURA_NN_POINTWISE", "cudnn")
    with pytest.raises(ValueError, match="GEMM"):
        export_ablation(candidate, cohort, tmp_path, 384)
    assert export_ablation(candidate, cohort, tmp_path, 320)[1] in pins

    raw = source.read_bytes()
    source.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="manifest SHA256"):
        export_ablation(candidate, cohort, tmp_path, 224)
    source.write_bytes(raw)
    (folder / "weights.bin").write_bytes(b"modified")
    with pytest.raises(ValueError, match="weights SHA256"):
        export_ablation(candidate, cohort, tmp_path, 256)
    assert calls == [192]


def test_reject_changed_graph_even_with_valid_pin(tmp_path, candidate, monkeypatch):
    def export(c, data, folder, side):
        source, _ = bundle(folder, Fiber9Q(), c.sha256, {}, side)
        doc = json.loads(source.read_text())
        op = next(op for op in doc["ops"] if op["id"] == "enc0_0_expand")
        op.update(kernel=3, padding=1)
        write_json(source, doc)
        return source, sha(source)

    monkeypatch.setattr(trace_ckpts, "export_candidate", export)
    monkeypatch.delenv("SPREZZATURA_NN_POINTWISE", raising=False)
    with pytest.raises(ValueError, match="graph"):
        export_ablation(candidate, object(), tmp_path, 384)


def test_reject_other_shapes_and_models_before_loading(tmp_path, candidate):
    for n in (128, 193, 200, 232, 352, 392, 192.0, True):
        with pytest.raises(ValueError, match="side"):
            export_ablation(candidate, object(), tmp_path, n)
    other = trace_ckpts.Candidate("Qual-V2", tmp_path, "b" * 64, 0, None)
    with pytest.raises(ValueError, match="V2"):
        export_ablation(other, object(), tmp_path, 192)
    assert not (tmp_path / "source192").exists()


def test_large_expansion_is_never_exempt(tmp_path, candidate, monkeypatch):
    monkeypatch.setitem(DEFAULT, "expansion", 3)
    with pytest.raises(ValueError, match="architecture"):
        export_ablation(candidate, object(), tmp_path, 384)
    with pytest.raises(ValueError, match="stride"):
        export_ablation(candidate, object(), tmp_path, 320)
