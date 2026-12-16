"""Checkpoint ranking uses the same human observations as the V1 reference."""

import json

import numpy as np
import pytest
import torch
from fiber9q.bench import ground_truth
from fiber9q.v2_eval import _rank, evaluate


class Predictor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(0.0))
        self.drop = torch.nn.Dropout()

    def forward(self, x):
        assert not self.training and not self.drop.training
        assert torch.is_inference_mode_enabled()
        return self.bias + x


def window(x=0, good=True):
    y = torch.zeros(1, 16, 8, 8, 8)
    y[:, 4] = 1
    y[:, 3] = 5
    y[:, 1, 2, 2, 2:4] = 5
    y[:, 2, 2, 3, 2] = 5
    y[:, 11, 2, 2, 2] = -1 if good else 1
    labels = torch.full((1, 8, 8, 8), 255, dtype=torch.uint8)
    labels[:, 2, 2, 2:4] = 1
    labels[:, 2, 3, 2] = 2
    offset = torch.zeros_like(y[:, 7:10])
    offset[:, 1] = 0.25
    return {
        "window": {"split": "validation", "cube": "a", "origin_zyx": [0, 0, x]},
        "ct": y,
        "semantic": labels,
        "centre": labels != 255,
        "direction_valid": labels != 255,
        "direction": y[:, 4:7].clone(),
        "offset_valid": labels != 255,
        "offset": offset,
        "edge_index": torch.tensor([[2 * 512 + 146, 512 + 146, 0]]),
        "edge_sign": torch.tensor([[1, -1, 0]]),
    }


def test_v2_matches_v1_truth_and_restores_mixed_training_modes():
    net = Predictor()
    net.drop.eval()
    rows = [window(), window(1, False)]
    result = evaluate(net, rows)
    v1 = ground_truth([r["ct"].numpy() for r in rows], rows)
    assert result["windows"] == v1["windows"]
    assert result["macro"] == result["by_cube"]["a"] == v1["macro"]
    assert result["zero_offset_median_samples"] == 0.25
    assert result["macro"]["reviewed_fpr"] is None
    assert result["score"] == pytest.approx(0.4 + 0.25 + 0.15 / 32 + 0.1 + 0.075)
    assert net.training and not net.drop.training
    json.dumps(result, allow_nan=False)


def test_negative_links_with_different_local_coordinates_are_counted_once():
    rows = [window(), window(1, False), window(2)]
    # The second crop observes the first negative at a new local position.
    rows[1]["edge_index"][0, 1] -= 1
    rows[1]["ct"][0, 11, 2, 2, 1] = 1
    result = evaluate(Predictor(), rows)
    support = result["support"]
    assert support["negative_links"] == 3
    assert support["distinct_negative_links"] == 2
    assert support["negative_windows"] == 3
    assert support["false_bridge_rate_distinct"] == 0.25
    assert result["macro"]["false_bridge_rate"] == pytest.approx(1 / 3)


def test_missing_support_earns_nothing_and_harmonic_mean_protects_both_axes():
    b = window()
    b["edge_sign"].zero_()
    b["direction_valid"].zero_()
    b["offset_valid"].zero_()
    b["ct"][:, 2].zero_()
    r = evaluate(Predictor(), [b])
    assert r["score"] == 0
    assert r["support"]["false_bridge_rate_distinct"] is None
    assert r["zero_offset_median_samples"] is None
    json.dumps(r, allow_nan=False)


def test_validation_guards_and_restore_on_failure():
    model = Predictor()
    b = window()
    b["window"]["split"] = "test"
    with pytest.raises(ValueError, match="validation"):
        evaluate(model, [b])
    b["window"]["split"] = "validation"
    b["ct"][0, 1, 0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        evaluate(model, [b])
    assert model.training and model.drop.training
    with pytest.raises(ValueError, match="validation"):
        evaluate(model, [])
    with pytest.raises(ValueError, match="64"):
        evaluate(model, [window()] * 40)


def test_full_rank_requires_negative_evidence_and_rejects_false_links():
    m = {
        "v_qual_recall": 0.8,
        "h_qual_recall": 0.6,
        "continuity": 1.0,
        "false_bridge_rate": None,
        "axial_deg": 0.0,
        "offset_median_samples": 0.0,
    }
    with pytest.raises(ValueError, match="missing validation evidence"):
        _rank(m, {}, full=True)
    ok, terms, _ = _rank(
        dict(m, false_bridge_rate=0.0), {i: [False] for i in range(50)}, full=True
    )
    assert terms["strict_family_harmonic"] == pytest.approx(2 * 0.8 * 0.6 / 1.4)
    bad, _, _ = _rank(
        dict(m, false_bridge_rate=1.0), {i: [True] for i in range(50)}, full=True
    )
    assert ok - bad == pytest.approx(0.15)


@pytest.mark.parametrize("origin", [[0, 1, 3], [9, 11, 13], [20, 16, 0]])
def test_same_physical_targets_in_larger_context(origin):
    from fiber9q.v2_eval import _context

    src = np.random.default_rng(11).integers(0, 255, (28, 28, 28), dtype=np.uint8)
    meta = {"origin_zyx": origin, "patch": 8}
    x, slices, start = _context(src, meta, 16)
    raw = src[tuple(slice(i, i + 16) for i in start)].astype(np.float32)
    expected = src[tuple(slice(i, i + 8) for i in origin)].astype(np.float32)
    np.testing.assert_allclose(
        x[(0, 0, *slices)].numpy(), (expected - raw.mean()) / raw.std(), atol=1e-6
    )
    with pytest.raises(ValueError, match="source cube"):
        _context(src, meta, 32)
