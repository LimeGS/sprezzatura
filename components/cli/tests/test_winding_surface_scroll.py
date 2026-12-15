"""Whole-scroll winding-surface inference: window grid, GPU reduction and plan integration."""

import itertools
import json

import numpy as np
import pytest
import torch

from winding_field import winding_surface, winding_surface_scroll as wss
from winding_field.util import file_sha


@pytest.mark.parametrize(
    "boxes,ratio,window,overlap,extent",
    [
        ([[0, 401, 0, 401, 0, 401]], 4, 192, 32, (1000, 1000, 1000)),
        ([[8, 401, 0, 201, 0, 97]], 4, 192, 32, (420, 300, 100)),
        ([[0, 65, 0, 65, 0, 65], [200, 265, 0, 65, 0, 65]], 4, 48, 16, (300, 80, 80)),
        ([[3, 40, 5, 30, 7, 50]], 1, 16, 4, (40, 30, 50)),
    ],
)
def test_window_grid_covers_every_field_node(boxes, ratio, window, overlap, extent):
    windows = wss.window_grid(boxes, ratio, window, overlap, extent)
    covered = set()
    for w in windows:
        lo, shape = w["lo_zyx"], w["shape_zyx"]
        assert all(lo[a] >= 0 and lo[a] + shape[a] <= extent[a] for a in range(3))
        assert all(n % ratio == 0 or lo[a] + n == extent[a] for a, n in enumerate(shape))
        covered.update(
            itertools.product(*(range(lo[a], lo[a] + shape[a], ratio) for a in range(3)))
        )
    for b in boxes:
        nodes = itertools.product(*(range(b[2 * a], b[2 * a + 1], ratio) for a in range(3)))
        missing = [n for n in nodes if n not in covered]
        assert not missing


def test_window_grid_refuses_unaligned_strides():
    with pytest.raises(ValueError, match="multiples"):
        wss.window_grid([[0, 100, 0, 100, 0, 100]], 4, 190, 30, (200, 200, 200))
    with pytest.raises(ValueError, match="multiples"):
        wss.window_grid([[0, 100, 0, 100, 0, 100]], 4, 192, 0, (200, 200, 200))


def _maps(shape, seed):
    """Smooth synthetic model maps on one window (batch of one, float32 like the model)."""
    rng = np.random.default_rng(seed)
    z, y, x = np.indices(shape, dtype=np.float64)
    phase = 0.11 * x + 0.03 * y + 0.2 * np.sin(z / 5.0) + 0.01 * rng.standard_normal(shape)
    prob = 0.5 + 0.45 * np.cos(2 * np.pi * phase)
    normal = rng.standard_normal((3, *shape)) * 0.3
    normal[0] += np.where(rng.random(shape) < 0.5, 1.0, -1.0)  # unsigned, as the model
    normal /= np.linalg.norm(normal, axis=0, keepdims=True)
    emb = rng.standard_normal((1, 4, *[n // 2 for n in shape]))
    return dict(
        surface_prob=torch.tensor(prob[None], dtype=torch.float32),
        phase=torch.tensor(phase[None], dtype=torch.float32),
        normal=torch.tensor(normal[None], dtype=torch.float32),
        embedding=torch.tensor(emb, dtype=torch.float32),
        padded_shape=tuple(shape),
    )


@pytest.mark.parametrize("ratio", [1, 2, 4])
def test_reduced_window_equals_per_tile_tile_at_field_nodes(tmp_path, ratio):
    """The reduced archive loads to the per-tile archive's fields at every ratio-th voxel."""
    import torch.nn.functional as F

    from winding_field._vendor.vesuvius.neural_tracing.winding_models.triton_kernels import (
        trilinear_upsample_3d,
    )
    from winding_surface_observations import load_tile_arrays, orient_tile_normals_to_phase

    shape = (24, 20, 16)
    spacing = np.array([2.5, 2.5, 2.5])
    maps = _maps(shape, 7)
    ct = np.full(shape, 9, np.uint8)
    ct[:3] = 0

    # Per-tile path (winding_surface._prepare_inferred, then the archive loaders).
    prob = np.clip(maps["surface_prob"][0].numpy(), 0, 1).astype(np.float32)
    prob = np.where(ct != 0, prob, 0.0).astype(np.float32)
    normal = maps["normal"][0].permute(1, 2, 3, 0).numpy()
    emb = F.normalize(trilinear_upsample_3d(maps["embedding"], shape), dim=1, eps=1e-6)
    aligned, _ = orient_tile_normals_to_phase(normal, maps["phase"][0].numpy(), prob, spacing)
    full = tmp_path / "full.npz"
    sha = winding_surface._write_npz_tile(
        full,
        dict(
            surface_prob=prob,
            normal_xyz=aligned.astype(np.float32),
            phase=maps["phase"][0].numpy(),
            embedding=emb[0].permute(1, 2, 3, 0).numpy().astype(np.float16),
            feather=winding_surface.tile_feather_weights(shape),
        ),
    )
    entry = dict(
        id="t",
        path=str(full),
        sha256=sha,
        origin_xyz=[0.0] * 3,
        spacing_xyz=spacing.tolist(),
        shape_zyx=list(shape),
    )
    ref = load_tile_arrays(entry)
    ref_cli = winding_surface._load_tile_arrays(entry, include_embedding=False)

    arrays = wss.reduce_window(maps, 0, ct, ratio, spacing, invalid=0)
    small = tmp_path / "small.npz"
    sha = wss._write(small, arrays)
    nodes = [len(range(0, n, ratio)) for n in shape]
    entry = dict(
        id="r",
        path=str(small),
        sha256=sha,
        origin_xyz=[0.0] * 3,
        spacing_xyz=(spacing * ratio).tolist(),
        shape_zyx=nodes,
    )
    got = load_tile_arrays(entry)
    got_cli = winding_surface._load_tile_arrays(entry, include_embedding=False)

    node = (slice(None, None, ratio),) * 3
    for a, b in ((ref, got), (ref_cli, got_cli)):
        np.testing.assert_array_equal(b.surface_prob, a.surface_prob[node])
        np.testing.assert_array_equal(b.phase, a.phase[node])
        np.testing.assert_allclose(b.grad_phi_xyz, a.grad_phi_xyz[node], rtol=0, atol=1e-12)
        np.testing.assert_allclose(b.normal_xyz, a.normal_xyz[node], rtol=0, atol=2e-7)
        np.testing.assert_array_equal(b.feather, a.feather[node])
    np.testing.assert_allclose(got.embedding, ref.embedding[node], rtol=0, atol=2e-3)


def test_air_window_has_no_support_and_keeps_feather():
    arrays = wss.empty_window((48, 40, 36), 4, 32)
    assert arrays["surface_prob"].shape == (12, 10, 9)
    assert not arrays["surface_prob"].any() and not arrays["grad_phi_xyz"].any()
    assert arrays["feather"].min() > 0
    assert wss.is_air(np.zeros((4, 4, 4)), invalid=0)
    assert wss.is_air(np.full((4, 4, 4), 3), air_max=5)
    assert not wss.is_air(np.full((4, 4, 4), 6), air_max=5)
    assert not wss.is_air(np.full((4, 4, 4), 6))


def test_manifest_box_keeps_touching_tiles_and_global_signs(tmp_path):
    from winding_surface_observations import load_winding_tiles_manifest

    tiles, signs = [], []
    for i in range(4):
        path = tmp_path / f"t{i}.npz"
        path.write_bytes(b"x" * (i + 1))
        tiles.append(
            dict(
                id=f"t{i}",
                path=path.name,
                sha256=file_sha(path),
                origin_xyz=[10.0 * i, 0.0, 0.0],
                shape_zyx=[3, 3, 3],
            )
        )
        signs.append(1 if i % 2 else -1)
    (tmp_path / "t3.npz").write_bytes(b"corrupt")  # outside the box: never hashed
    manifest = tmp_path / "m.json"
    manifest.write_text(
        json.dumps(
            dict(
                schema="winding-tiles-v1",
                frame="f",
                voxel_um=4.0,
                spacing_xyz=[4.0] * 3,
                tiles=tiles,
                tile_signs=signs,
                sync=dict(global_gauge_authority="radial"),
            )
        )
    )
    got = load_winding_tiles_manifest({"path": str(manifest)}, box_xyz=([5, 0, 0], [15, 1, 1]))
    assert [t["id"] for t in got["tiles"]] == ["t0", "t1"]
    assert got["tile_signs"] == [-1, 1]
    with pytest.raises(ValueError, match="hash mismatch"):
        load_winding_tiles_manifest({"path": str(manifest)})
    with pytest.raises(ValueError, match="no winding tile"):
        load_winding_tiles_manifest({"path": str(manifest)}, box_xyz=([500, 0, 0], [600, 1, 1]))


class _StubBatchEncoder:
    """Radial sheets around (x, y) = (64, 8); the CT stores each voxel's X index."""

    def __init__(self, path=None, device="cpu", offline=False):
        self.model = type("M", (), {"embed_dim": 8})()
        self.calls = 0

    def accelerate(self, **_):
        return self

    def forward_batch(self, cts):
        out = dict(surface_prob=[], phase=[], normal=[], embedding=[])
        for ct in cts:
            x0 = int(ct[0, 0, 0])
            z, y, x = np.indices(ct.shape, dtype=np.float64)
            dx, dy = (x + x0) - 64.0, y - 8.0
            r = np.hypot(dx, dy)
            phi = r / 4.0
            inv = 1.0 / np.maximum(r, 1e-6)
            n = np.zeros((3, *ct.shape))
            n[0] = np.where(r > 1e-6, dx * inv, 1.0)
            n[1] = np.where(r > 1e-6, dy * inv, 0.0)
            emb = np.zeros((8, *ct.shape))
            zi, yi, xi = np.indices(ct.shape)
            emb[np.mod(np.rint(phi).astype(np.int64), 8), zi, yi, xi] = 1.0
            # Alternate the model's sign per window, as an unsigned model would.
            s = -1.0 if self.calls % 2 else 1.0
            self.calls += 1
            out["surface_prob"].append(0.15 + 0.80 * (0.5 + 0.5 * np.cos(2.0 * np.pi * phi)))
            out["phase"].append(s * phi)
            out["normal"].append(s * n)
            out["embedding"].append(emb)
        maps = {k: torch.tensor(np.stack(v), dtype=torch.float32) for k, v in out.items()}
        maps["padded_shape"] = tuple(cts[0].shape)
        return maps


def test_scroll_plan_infers_once_and_tiles_import_global_signs(tmp_path, monkeypatch):
    import sqlite3

    from avf_spline_generator.afv import export_afv
    from ct_fixture import write_ct

    from winding_field import models, scroll
    from winding_field.field import open_field

    shape, spacing = (8, 16, 128), (9.6, 9.6, 9.6)
    _, _, gx = np.indices(shape, dtype=np.uint8)
    source = write_ct(tmp_path / "scroll.zarr", gx.astype(np.uint8), spacing=spacing, chunk=64)
    afv_path = tmp_path / "fibres.afv"
    fibres = []
    for x_k in (16.0, 32.0, 48.0, 80.0, 96.0, 112.0):
        pts = np.array([[x_k, 8.0, 1.5], [x_k, 8.0, 3.5], [x_k, 8.0, 5.5]])
        fibres.append((2, (pts - 0.5) / 2.0))
    export_afv(fibres, afv_path, voxel_um=9.6, origin_xyz=[0.0] * 3, volume_shape=shape)
    with sqlite3.connect(str(afv_path)) as conn:
        conn.execute("DELETE FROM metadata WHERE key='frame'")
    geom_path = tmp_path / "fibres_geometry.json"
    geom_path.write_text(
        json.dumps(dict(source=str(source), origin_xyz_um=[0.0] * 3, spacing_xyz_um=list(spacing)))
    )
    ckpt = tmp_path / "ws.pt"
    ckpt.write_bytes(b"scroll-ws-checkpoint")
    monkeypatch.setattr(models, "WINDING_SURFACE_MODEL_SHA", file_sha(ckpt))
    stub = _StubBatchEncoder()
    monkeypatch.setattr(models, "WindingSurfaceEncoder", lambda **kw: stub)

    plan_dir = tmp_path / "plan"
    res = scroll.plan(scroll._parser().parse_args([
        "plan", "--surface-model", "winding-surface", "--source", str(source),
        "--voxel-um", "9.6", "--level", "0", "--field-spacing-um", "9.6",
        "--tile-nodes", "64", "--overlap-nodes", "16", "--fibres", str(afv_path),
        "--fibres-geometry", str(geom_path), "--winding-model-path", str(ckpt),
        "--winding-tile-size", "32", "--winding-overlap", "16", "--winding-batch", "3",
        "--sweeps", "1", "--device", "cpu", "--threads", "1",
        "--run-arg=--reserve-gib", "--run-arg=0", "--run-arg=--maxiter", "--run-arg=300",
        "--output", str(plan_dir),
    ]))  # fmt: skip
    assert res["supported_tiles"] == 2
    doc = json.loads((plan_dir / "TILES.json").read_text())
    assert doc["winding_surface"]["windows"] > 0
    args = doc["run_args"]
    assert args[args.index("--winding-tiles") + 1].endswith("winding-surface/winding_tiles.json")
    assert "--winding-model-path" not in args and "--winding-tile-size" not in args

    tiles = scroll.run_tiles(scroll._parser().parse_args(
        ["tiles", str(plan_dir), "--gpus", "", "--jobs", "1"]
    ))  # fmt: skip
    assert tiles["status"] == "TILES_DONE", tiles
    manifest = json.loads((plan_dir / "winding-surface/winding_tiles.json").read_text())
    assert stub.calls == len(manifest["tiles"]) == doc["winding_surface"]["windows"]
    assert set(manifest["tile_signs"]) == {-1, 1}
    for tid in ("000-000-000", "000-000-001"):
        receipt = json.loads((plan_dir / "tiles" / tid / "WINDING_SURFACE.json").read_text())
        assert receipt["mode"] == "imported"
        assert receipt["sync"]["mode"] == "global_manifest"
        index = {t["id"]: i for i, t in enumerate(manifest["tiles"])}
        ids = list(receipt["tile_hashes"])
        assert 0 < len(ids) < len(manifest["tiles"])
        assert receipt["signs"] == [manifest["tile_signs"][index[i]] for i in ids]
        assert not (plan_dir / "tiles" / tid / "winding-surface-source").exists()

    merged = tmp_path / "merged"
    out = scroll.merge(scroll._parser().parse_args(
        ["merge", str(plan_dir), "--workers", "1", "--join", "overlap", "--output", str(merged)]
    ))  # fmt: skip
    assert out["status"] == "MERGED"
    meta = json.loads((merged / "FIELD.json").read_text())
    # Both tiles take the same global signs: the merge has nothing to flip.
    assert meta["join"]["sign_sync"]["flipped_tiles"] == 0
    assert meta["worst_seam_p95_abs_dW"] < 0.8
    with open_field(merged) as fsrc:
        vals, obs = fsrc.read([0, 0, 0], list(fsrc.shape))
    assert obs.mean() > 0.5 and np.isfinite(vals).all()
    assert vals[4, 8, 120] > vals[4, 8, 70] and vals[4, 8, 8] > vals[4, 8, 58]
    # A second run reuses the published windows without the model.
    calls = stub.calls
    assert scroll.run_tiles(scroll._parser().parse_args(
        ["tiles", str(plan_dir), "--gpus", "", "--jobs", "1"]
    ))["status"] == "TILES_DONE"  # fmt: skip
    assert stub.calls == calls
    receipt_path = plan_dir / "tiles/000-000-000/WINDING_SURFACE.json"
    original_receipt = receipt_path.read_bytes()
    receipt = json.loads(original_receipt)
    receipt["manifest_sha256"] = "0" * 64
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="another winding publication"):
        scroll.run_tiles(
            scroll._parser().parse_args(["tiles", str(plan_dir), "--gpus", "", "--jobs", "1"])
        )

    receipt_path.write_bytes(original_receipt)
    # A standalone merge may occur after a different prediction was published.
    manifest_path = plan_dir / "winding-surface/winding_tiles.json"
    manifest["tile_signs"][0] *= -1
    manifest_path.write_text(json.dumps(manifest))
    proof_path = manifest_path.with_name("winding_receipt.json")
    proof = json.loads(proof_path.read_bytes())
    proof["manifest_sha256"] = file_sha(manifest_path)
    proof_path.write_text(json.dumps(proof))
    rejected = tmp_path / "stale-merge"
    with pytest.raises(ValueError, match="another winding publication"):
        scroll.merge(
            scroll._parser().parse_args(
                [
                    "merge",
                    str(plan_dir),
                    "--workers",
                    "1",
                    "--join",
                    "overlap",
                    "--output",
                    str(rejected),
                ]
            )
        )
    assert not rejected.exists()


def test_winding_immutable_publication_and_partial_recovery(tmp_path, monkeypatch):
    from winding_field import models

    class Volume:
        data = np.indices((8, 16, 56), dtype=np.uint8)[2]
        identity = {"source": "fixture", "level": 0}

        def sample(self, idx):
            return self.data[np.ix_(*idx)]

    volume = Volume()
    weights = tmp_path / "weights"
    weights.write_bytes(b"model A")
    monkeypatch.setattr(models, "WINDING_SURFACE_MODEL_SHA", file_sha(weights))
    stub = _StubBatchEncoder()
    monkeypatch.setattr(models, "WindingSurfaceEncoder", lambda **kw: stub)
    path, count = wss.plan_section(
        tmp_path,
        {"ratio": 2},
        [{"supported": True, "roi": [0, 8, 0, 16, 0, 56]}],
        volume_shape=volume.data.shape,
        voxel_spacing_um=8.64,
        origin_xyz=[0.0, 0.0, 0.0],
        frame="fixture",
        model_path=weights,
        window=32,
        overlap=8,
    )
    assert count == 2

    def infer():
        return wss.infer(tmp_path, device="cpu", volume=volume, log=lambda _: None)

    assert infer()["status"] == "READY"
    assert infer()["status"] == "READY" and stub.calls == count
    original = path.read_bytes()
    volume.data[:, :, 0] = 42
    with pytest.raises(ValueError):
        infer()
    assert path.read_bytes() == original and stub.calls == count

    path.unlink()
    assert infer()["status"] == "READY" and stub.calls == count + 1
    manifest = json.loads(path.read_bytes())
    original = path.read_bytes()
    manifest["tile_signs"][0] *= -1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        infer()
    path.write_bytes(original)
    archive = path.parent / manifest["tiles"][0]["path"]
    saved = archive.read_bytes()
    archive.write_bytes(saved + b"broken")
    with pytest.raises(ValueError):
        infer()
    archive.write_bytes(saved)
    record = archive.with_suffix(".json")
    saved_record = record.read_bytes()
    record.write_text("{}")
    with pytest.raises(ValueError):
        infer()
    record.write_bytes(saved_record)
    proof = path.parent / "winding_receipt.json"
    saved_proof = proof.read_bytes()
    proof.unlink()
    with pytest.raises(ValueError):
        infer()
    proof.write_bytes(saved_proof)
    plan = path.parent / "PLAN.json"
    plan.write_bytes(plan.read_bytes() + b" ")
    with pytest.raises(ValueError):
        infer()
    plan.write_bytes(plan.read_bytes()[:-1])
    volume.identity["level"] = 1
    with pytest.raises(ValueError):
        infer()
    volume.identity["level"] = 0
    weights.write_bytes(b"model B")
    with pytest.raises(ValueError):
        infer()
    monkeypatch.setattr(models, "WINDING_SURFACE_MODEL_SHA", file_sha(weights))
    with pytest.raises(ValueError):
        infer()
    path.unlink()
    assert infer()["status"] == "READY" and stub.calls == 2 * count + 1
    assert json.loads(path.read_bytes())["checkpoint_sha256"] == file_sha(weights)


def test_window_record_hash_is_private_to_producing_shard(tmp_path, monkeypatch):
    from pathlib import Path

    path = tmp_path / "window.npz"
    replace = Path.replace
    hashes = []

    def compete(temp, target):
        hashes.append(file_sha(temp))
        result = replace(temp, target)
        # A second, manually submitted shard publishes before this one returns.
        target.write_bytes(b"other shard")
        return result

    monkeypatch.setattr(Path, "replace", compete)
    actual = wss._write(path, {"surface_prob": np.array([0.75])})
    assert hashes == [actual]
    assert file_sha(path) != actual
