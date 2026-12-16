"""Exercise downstream controls on actual native solves with synthetic traces."""

import json
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from fiber9q import downstream as ds
from fiber9q import export
from fiber9q.model import TINY, Fiber9Q, low


def test_does_not_trust_local_pin(tmp_path):
    path = tmp_path / "run.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="manifest SHA-256"):
        ds.compare(path, "0" * 64, path, ds.digest(path))


def _traces(path, shift=0):
    with path.open("wb") as f:
        f.write(b"SPZFIBR1")
        for family in (0, 1):
            f.write(struct.pack("<BI", family, 2))
            f.write(struct.pack("<6f", 1, 1, 10 + shift, 8, 1, 10 + shift))


def _run(binary, root, role, model, checkpoint):
    # Fixtures deliberately bypass inference. Products exercise the native
    # solver, mesh, flatten, render and verify stages, not model accuracy.
    root.mkdir()
    profile = {} if role == "bf16" else {"enc1_0_expand": low("fp8")}
    export.bundle(root / "model", model, checkpoint, profile, 32)
    ct = np.zeros((32, 32, 32), np.uint8)
    ct[10:12] = 240
    ct[18:20] = 240
    np.save(root / "ct.npy", ct)
    (root / "stream").mkdir()
    _traces(root / "stream/fibres.bin")
    (root / "stream/pairs.bin").write_bytes(
        b"SPZPAIR1" + struct.pack("<7fI", 1, 1, 10, 8, 1, 10, 0.9, 0)
    )
    recipe = {
        "schema": "sprezzatura-native-v1",
        "frame": "local",
        "calibration": "9 um",
        "sheet_step": 1,
        "ct": "ct.npy",
        "grid": {
            "shape_zyx": list(ct.shape),
            "spacing_xyz": [9] * 3,
            "origin_xyz": [0] * 3,
        },
        "fibres": {
            "fibre_pairs": "stream/pairs.bin",
            "origin_um": [0] * 3,
            "spacing_um": [9] * 3,
        },
        "surface": {"level": 0.5, "width": 32, "height": 32, "offsets_um": [0]},
    }
    (root / "recipe.json").write_text(json.dumps(recipe))
    subprocess.run(
        [binary, "run", "--config", "recipe.json", "--output", "run"],
        cwd=root,
        check=True,
    )
    verify = subprocess.check_output([binary, "verify", "--output", "run"], cwd=root)
    (root / "verify.stdout").write_bytes(verify)
    path = root / "run.json"
    path.write_text(
        json.dumps(
            {
                "schema": "fiber9q-reconstruction-v1",
                "role": role,
                "checkpoint_sha256": checkpoint,
                "sheet_step": 1,
                "files": {name: ds.digest(root / name) for name in ds.FILES},
            }
        )
    )
    return path


def test_matched_native_reconstruction_and_corruption(tmp_path):
    default = Path(__file__).resolve().parents[3] / "build/cpp/sprezzatura"
    binary = Path(os.getenv("SPREZZATURA_COORDINATOR", default)).resolve()
    if not binary.is_file():
        pytest.skip("set SPREZZATURA_COORDINATOR to the native binary")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        model = Fiber9Q(TINY)
    checkpoint = export.save(
        tmp_path / "m.pt", {"config": TINY, "model": model.state_dict(), "layers": {}}
    )
    a, b = (
        _run(binary, tmp_path / key, key, model, checkpoint)
        for key in ("bf16", "candidate")
    )
    out = tmp_path / "result.json"
    args = [
        "--bf16",
        str(a),
        "--bf16-sha256",
        ds.digest(a),
        "--candidate",
        str(b),
        "--candidate-sha256",
        ds.digest(b),
        "--out",
        str(out),
    ]
    assert ds.main(args) == 0
    report = ds.read(out)
    assert report["passed"] and not report["deployable"]
    assert set(report["metrics"]) == {"fibres", "field", "mesh", "uv", "grid"}
    assert not (a.parent / "supported.npy").exists()

    manifest = ds.read(b)
    b.write_text(json.dumps({**manifest, "sheet_step": 2}))
    with pytest.raises(ValueError, match="sheet step"):
        ds.compare(a, ds.digest(a), b, ds.digest(b))
    b.write_text(json.dumps({**manifest, "checkpoint_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="bundle identity"):
        ds.compare(a, ds.digest(a), b, ds.digest(b))

    pairs = b.parent / "stream/pairs.bin"
    original = pairs.read_bytes()
    pairs.write_bytes(original + original[8:])
    files = {**manifest["files"], "stream/pairs.bin": ds.digest(pairs)}
    b.write_text(json.dumps({**manifest, "files": files}))
    with pytest.raises(ValueError, match="source bytes"):
        ds.compare(a, ds.digest(a), b, ds.digest(b))
    pairs.write_bytes(original)

    traces = b.parent / "stream/fibres.bin"
    _traces(traces, 2)
    b.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ds.compare(a, ds.digest(a), b, ds.digest(b))
    manifest["files"]["stream/fibres.bin"] = ds.digest(traces)
    b.write_text(json.dumps(manifest))
    r = ds.compare(a, ds.digest(a), b, ds.digest(b))
    assert not r["passed"] and "family 0 hausdorff_p95" in r["violations"]

    (b.parent / "run/mesh/data/mesh.obj").write_text("changed")
    with pytest.raises(ValueError, match="damaged mesh"):
        ds.compare(a, ds.digest(a), b, ds.digest(b))
