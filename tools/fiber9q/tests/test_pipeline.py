"""End-to-end contracts without CT downloads or private weights."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from fiber9q.bench import fidelity
from fiber9q.export import export, load, native, save, sha, write_json
from fiber9q.final import frozen
from fiber9q.model import TINY, Fiber9Q, _Normalize, low
from fiber9q.train import fit


class Fixture:
    fingerprint = "fixture"

    @property
    def splits(self):
        return {"train": [{}], "validation": [{}]}

    def train(self, count, side, seed, start):
        samples = []
        for i in range(start, start + count):
            ct = torch.randn(
                1, side, side, side, generator=torch.Generator().manual_seed(seed + i)
            )
            sem = torch.full((side,) * 3, 255, dtype=torch.uint8)
            sem[1:6, 3, 4] = 1
            mask = sem == 1
            direct = torch.zeros(3, side, side, side)
            direct[2, mask] = 1.0
            samples.append(
                {
                    "ct": ct,
                    "semantic": sem,
                    "centre": mask,
                    "instances": mask.int(),
                    "parent": mask.int(),
                    "direction": direct,
                    "direction_valid": mask,
                    "offset": torch.zeros_like(direct),
                    "offset_valid": mask,
                    "pu_exclude": torch.zeros_like(mask),
                }
            )
        return samples


def test_moments_backward():
    torch.manual_seed(101)
    x = torch.randn(2, 16, 4, 4, 4, requires_grad=True)
    n = torch.nn.GroupNorm(2, 16)
    result = _Normalize.apply(x, n.weight, n.bias, 2, n.eps)
    target = n(x)
    torch.testing.assert_close(result, target)
    v = torch.randn_like(x)
    params = (x, n.weight, n.bias)
    for a, b in zip(
        torch.autograd.grad(result, params, v),
        torch.autograd.grad(target, params, v),
        strict=True,
    ):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_resume_exact_and_pin(tmp_path):
    cfg = json.loads((Path(__file__).parents[1] / "configs/smoke.json").read_text())
    cfg.update(steps=4, side=8, warm=0.5, ramp=0.25, accumulate=2)
    plan = {"enc1_0_reduce": low("fp8")}
    together = fit(
        Fixture(), cfg, tmp_path / "one", "cpu", layers=plan, milestones=(2,)
    )
    first = fit(Fixture(), cfg, tmp_path / "two", "cpu", until=2)[2]
    rest = fit(
        Fixture(),
        cfg,
        tmp_path / "branch",
        "cpu",
        layers=plan,
        parent=first,
        branch=True,
        until=3,
    )[3]
    last = fit(Fixture(), cfg, tmp_path / "rest", "cpu", parent=rest)[4]
    m, s = load(last.path, last.pin)
    expected, _ = load(together[4].path, together[4].pin)
    for a, b in zip(m.parameters(), expected.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert s["mix"] == 1 and s["step"] == 4
    assert all(
        t.dtype == torch.float32
        for state in s["optimizer"]["state"].values()
        for t in state.values()
    )
    with pytest.raises(ValueError, match="SHA256"):
        load(last.path, "0" * 64)
    with pytest.raises(ValueError, match="reviewed"):
        fit(Fixture(), cfg, tmp_path / "negative", "cpu", loss={"pu_weight": 0})
    with pytest.raises(ValueError, match="lineage"):
        fit(
            Fixture(),
            cfg,
            tmp_path / "bad",
            "cpu",
            layers=plan,
            parent=rest,
            branch=True,
        )


def test_fidelity_rejects_one_family_and_nan():
    a = np.zeros((1, 1, 16, 4, 4, 4), np.float32)
    b = a.copy()
    b[:, :, 1] = 0.005
    assert not fidelity(a, b)["passed"]
    b[:, :, 1] = np.nan
    with pytest.raises(ValueError):
        fidelity(a, b)


def test_reserved_requires_pin_and_validation(tmp_path):
    study = {
        "schema": "fiber9q-study-v1",
        "test_opened": False,
        "cohort": "fixture",
        "config": {"windows": None},
        "results": {"C": {"passed_geometry": False}},
    }
    path = tmp_path / "summary.json"
    write_json(path, study)
    with pytest.raises(ValueError, match="SHA256"):
        frozen(tmp_path, "1" * 64, "C", Fixture(), tmp_path)
    with pytest.raises(ValueError, match="diagnostic"):
        frozen(tmp_path, sha(path), "C", Fixture(), tmp_path)


@pytest.mark.parametrize("kind", ["bf16", "fp8", "mixed", "smooth"])
def test_native_export(tmp_path, kind, monkeypatch):
    binary = Path(
        os.getenv("FIBER9_WORKER", "build/cpp/sprezzatura-nn-fiber9")
    ).resolve()
    if not binary.exists():
        pytest.skip("build the native Fiber9Q worker to check inference")
    torch.manual_seed(972)
    m = Fiber9Q(TINY)
    p = tmp_path / "train.pt"
    layers = {}
    if kind != "bf16":
        layers = {
            k: low("fp8" if kind == "fp8" else formats[-1])
            for k, formats in m.eligible().items()
        }
    if kind == "smooth":
        for k, spec in layers.items():
            spec.update(
                smoothquant_alpha=0.45,
                input_max=[1.2] * m.affines[k].in_channels,
                smoothquant_pow2=True,
                weight_clip=0.95,
                activation_clip=0.96,
            )
        layers.update(
            head={"precision": "bf16"},
            up0={"precision": "fp32"},
            skip0={"precision": "fp32"},
        )
    pin = save(p, {"config": TINY, "layers": layers, "model": m.state_dict()})
    binding = export(tmp_path / "export", p, pin, 8)
    rows = [{"ct": torch.randn(1, 1, 8, 8, 8)}, {"ct": torch.zeros(1, 1, 8, 8, 8)}]
    monkeypatch.setenv("SPREZZATURA_NN_PROFILE", "1")
    y, logs, _ = native(binary, binding, pin, rows, warmup=0, repeat=2, profile=True)
    assert len(logs) == 2 and all(
        set(row["layers_ms"]) == {o["id"] for o in m.ops} for row in logs
    )
    assert fidelity(np.stack([m(b["ct"], layers).detach().numpy() for b in rows]), y)[
        "passed"
    ]
    if kind != "mixed":
        return
    monkeypatch.delenv("SPREZZATURA_NN_PROFILE")
    path, digest = binding
    info = json.loads(path.read_text())
    info["config"]["depths"][0] = 1
    write_json(path, info)

    def reject(expected):
        r = subprocess.run(
            [binary, path, expected, "cpu"], input=b"", capture_output=True, check=False
        )
        assert r.returncode != 0 and not r.stdout

    reject(digest)
    reject(sha(path))
    info["config"]["depths"][0] = 0
    write_json(path, info)
    (path.parent / "weights.bin").write_bytes(b"truncated")
    reject(sha(path))


def test_cudnn_stride_limit():
    config = {"widths": [128], "depths": [1], "expansion": 4, "protect": ["stem"]}
    model = Fiber9Q(config)
    model.check_side(128)
    with pytest.raises(ValueError, match="stride"):
        model.check_side(192)


def test_replay_rejects_changed_bundle(tmp_path):
    from fiber9q.replay import bindings

    folder = tmp_path / "A" / "candidate"
    folder.mkdir(parents=True)
    info = {"checkpoint_sha256": "a" * 64, "config": TINY, "side": 24, "profile": {}}
    path = folder / "manifest.json"
    write_json(path, info)
    record = {"manifest_sha256": sha(path)}
    study = {
        "results": {
            "A": {
                "native": record,
                "reference": record,
                "checkpoint_sha256": info["checkpoint_sha256"],
            }
        },
        "config": {"model": TINY, "side": 24},
    }
    assert len(list(bindings(tmp_path, study))) == 1
    write_json(path, {**info, "side": 16})
    with pytest.raises(ValueError, match="manifest"):
        list(bindings(tmp_path, study))
