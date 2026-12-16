"""Acceptance cases for data isolation, calibrated proposals and strict joint gates."""

import json
from copy import deepcopy

import pytest
import torch
from fiber9q.search import calibrate, optimize
from torch import nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.affines = nn.ModuleDict(
            {key: nn.Conv3d(32, 32, 1) for key in ("a", "b", "head")}
        )
        for layer in self.affines.values():
            # Avoid cancellation, outliers and vanishing signals in the fixture.
            nn.init.constant_(layer.weight, 1 / 32)
            nn.init.zeros_(layer.bias)

    def eligible(self):
        return {"a": ("fp8", "nvfp4"), "b": ("fp8",)}

    def forward(self, x, observe=None):
        for key, op in self.affines.items():
            x = op(x) if observe is None else observe(key, x, lambda op=op, x=x: op(x))
        return x


@pytest.fixture
def calibration():
    return calibrate(
        Net(),
        [torch.ones(1, 32, 8, 8, 8)] * 2,
        native_ms={"a": [4, 3, 5], "b": [2], "head": [1]},
    )


def test_calibration(calibration):
    a = calibration["layers"]["a"]
    assert a["cost_ms"] == 4
    assert a["input_max"] == [1] * 32
    assert sum(a["input_histogram"]) == 2 * 32 * 8**3
    assert a["input_histogram"][127 * 16] == 2 * 32 * 8**3
    assert a["torch_ms"] > 0
    assert a["rms"] == 1.0
    assert calibration["reference_ms"] > 0
    assert not calibration["layers"]["head"]["eligible"]
    json.dumps(calibration, allow_nan=False)


def test_reject_leaks_and_corrupt_samples():
    net = Net().train()
    x = torch.ones(1, 32, 4, 4, 4)
    with pytest.raises(ValueError, match="split"):
        calibrate(net, [{"ct": x, "window": {"split": "search"}}])
    with pytest.raises(ValueError, match="finite"):
        calibrate(net, [x * torch.nan])
    with pytest.raises(ValueError, match="timing"):
        calibrate(net, [x], {"a": [0]})
    with pytest.raises(ValueError, match="shape"):
        calibrate(net, [x, x[..., :-1]])
    with pytest.raises(ValueError, match="empty"):
        calibrate(net, [])
    assert net.training


def test_mixed_only_preserves_joint_failure(calibration):
    seen = []

    def evaluate(profile):
        seen.append(profile)
        return {"passed": len(profile) == 1, "penalty": len(profile) * 0.1}

    trial = optimize(calibration, evaluate, budget=4, require_all=True, smooth=False)
    assert trial["status"] == "bf16" and trial["layers"] == {}
    assert len(seen) == 4 and any(len(p) == 1 for p in seen)
    assert trial["diagnostic_layers"] in seen
    assert {spec["weights"] for spec in trial["diagnostic_layers"].values()} == {
        "fp8",
        "nvfp4",
    }
    assert all("smoothquant_alpha" not in cfg for p in seen for cfg in p.values())
    assert all("head" not in p for p in seen)
    assert not trial["frontier"]


def test_isolated_stays_when_joint_fails_and_emulation_has_no_speed(calibration):
    def evaluate(profile):
        return {"passed": len(profile) == 1, "penalty": 0.1, "latency_ms": 0.1}

    trial = optimize(calibration, evaluate, budget=15, formats=("fp8",), reference_ms=7)
    assert trial["status"] == "candidate" and set(trial["layers"]) == {"a"}
    assert all(row["measured_speedup"] is None for row in trial["history"])
    assert any(len(row["layers"]) == 2 for row in trial["history"])
    assert trial["frontier"]
    assert not trial["validated"]
    assert any(
        "weight_clip" in cfg for r in trial["history"] for cfg in r["layers"].values()
    )
    assert any(
        "activation_clip" in cfg
        for r in trial["history"]
        for cfg in r["layers"].values()
    )
    json.dumps(trial, allow_nan=False)


def test_native_ranking_uses_measured_joint_results(calibration):
    def evaluate(profile):
        ms = 4 if list(profile) == ["b"] else 7
        return {"passed": True, "penalty": 0.3, "latency_ms": ms}

    trial = optimize(
        calibration,
        evaluate,
        formats=("fp8",),
        budget=5,
        reference_ms=7,
        timing_source="native",
    )
    assert set(trial["layers"]) == {"b"}
    assert trial["frontier"][0]["measured_speedup"] == 1.75
    with pytest.raises(ValueError, match="latency"):
        optimize(
            calibration,
            lambda _: {"passed": True, "penalty": 0.1},
            reference_ms=7,
            timing_source="native",
            budget=1,
        )


def test_outlier_protection_and_scales():
    x = torch.ones(1, 32, 8, 8, 8)
    x[:, 2] = 64
    stats = calibrate(Net(), [x])
    assert stats["layers"]["a"]["outliers"]["activation"] == [2]
    seen = []

    def evaluate(profile):
        seen.append(profile)
        return {"passed": False, "penalty": 1.1}

    optimize(stats, evaluate, smooth=False, budget=10)
    assert seen and all("a" not in p for p in seen)
    trial = optimize(stats, evaluate, budget=1, require_smooth=True, require_all=True)
    assert trial["diagnostic_layers"]["a"]["input_max"][2] == 64
    assert trial["diagnostic_layers"]["a"]["smoothquant_alpha"] == 0.5
    assert trial["layers"] == {}


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1])
def test_nonfinite_or_invalid_penalty(calibration, bad):
    with pytest.raises(ValueError, match="penalty"):
        optimize(calibration, lambda _: {"passed": True, "penalty": bad}, budget=1)


def test_empty_or_incompatible_inventory(calibration):
    bad = deepcopy(calibration)
    bad["layers"]["a"]["eligible"] = ["fp8"]
    assert not optimize(
        bad, lambda _: pytest.fail("invalid combination"), budget=1, require_all=True
    )["diagnostic_layers"]


@pytest.mark.parametrize(
    "fields", [{"penalty": 1.01}, {"violations": ["node_loss"]}, {"unsupported": True}]
)
def test_conflicting_or_fallback_result_cannot_win(calibration, fields):
    result = optimize(
        calibration, lambda _: {"passed": True, "penalty": 0.1, **fields}, budget=3
    )
    assert result["status"] == "bf16" and not result["layers"]
    assert not result["frontier"] and not any(result["targets"].values())
    if fields.get("unsupported"):
        assert result["diagnostic_layers"] == {}


def test_sensitive_site_is_removed_in_joint_recheck():
    net = Net()
    net.affines["c"] = nn.Conv3d(32, 32, 1)
    net.eligible = lambda: {key: ("fp8",) for key in ("a", "b", "c")}
    stats = calibrate(
        net, [torch.ones(1, 32, 8, 8, 8)], {"a": 3, "b": 4, "head": 1, "c": 2}
    )

    def score(profile):
        return {"passed": "b" not in profile, "penalty": 2 if "b" in profile else 0.3}

    trial = optimize(stats, score, budget=5, reference_ms=10)
    assert set(trial["layers"]) == {"a", "c"}
    assert trial["history"][trial["selected_trial"]]["kind"] == "joint"


def test_small_mixed_fallback_is_tested_and_cost_aware():
    net = Net()
    net.eligible = lambda: {n: ("fp8", "nvfp4") for n in net.affines}
    stats = calibrate(net, [torch.ones(1, 32, 8, 8, 8)], {"a": 3, "b": 1, "head": 2})

    def evaluate(profile):
        return {"passed": False, "penalty": len(profile)}

    trial = optimize(stats, evaluate, budget=4, require_all=True)
    assert trial["history"][0]["layers"]["a"]["weights"] == "nvfp4"
    assert trial["history"][0]["layers"]["b"]["weights"] == "fp8"
    assert len(trial["diagnostic_layers"]) == 2
    assert len(trial["sensitivity"]) == 2
    assert not trial["layers"]
