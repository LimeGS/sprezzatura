"""Compare Lasagna forward flattening on an immutable material grid.

Use a trusted ScrollPrize/villa checkout at REVISION and its Lasagna Python
environment. This benchmark calls upstream model initialization and optimization
directly. It bypasses TIFF I/O and inverse rasterization. Only the UV map varies.
No third-party source or CT data is distributed here.

python benchmarks/turn_slim/lasagna_compare.py /path/to/villa/lasagna /data/crop /tmp/result --steps 450 100 100

Input xyz.npy is in microns. mask.npy is a boolean grid. Output uv.npy is in
XY pixels per material vertex. stats.json reports dimensionless fractions.
The default schedule is the full upstream profile. Shorter schedules are probes.
"""

import argparse
import json
import math
import sys
import time
from hashlib import file_digest
from pathlib import Path

import numpy as np
from fan_bound import grid

REVISION = "1ec15da6be71c8d912a9ae9faec825dd2c40a1ae"
PROFILE = "configs/flatten_fast_nofilter.json"
SHA256 = {
    PROFILE: "6b394efccb438b5978e46f9d5dedd636e9b9f2f24893c79620f87c08298e46b4",
    "model.py": "f2308e8ce182ea3d5ca96d60dc77ec8db26be8c75c0d6c9359fe41e49aa5afda",
    "opt_loss_flatten.py": "8210ece41ff0cedd820d014954d633b0e2f5cb1656918a64da6f16906d32c424",
    "optimizer.py": "60e1cd8652c6a7ddf4af23c8c6195f13e6ea7f695869dafd77f12037e3e4af8a",
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def validate(xyz: np.ndarray, mask: np.ndarray, pitch: float) -> None:
    if mask.ndim != 2 or mask.dtype != np.bool_ or xyz.shape != (*mask.shape, 3):
        raise ValueError("Expected XYZ and boolean mask on the same grid")
    if not math.isfinite(pitch) or pitch <= 0:
        raise ValueError("Pixel pitch must be finite and positive")
    if not mask.any() or not np.isfinite(xyz[mask]).all():
        raise ValueError("Empty or nonfinite material support")


def score(xyz: np.ndarray, mask: np.ndarray, uv: np.ndarray, pitch: float) -> dict:
    """Measure both triangles of each original cell with the NE-SW diagonal."""
    validate(xyz, mask, pitch)
    if uv.shape != (*mask.shape, 2) or not np.isfinite(uv[mask]).all():
        raise ValueError("Invalid or missing UV correspondence")
    points, faces = grid(xyz.astype(np.float64, copy=False), mask)
    if not len(faces):
        raise ValueError("No complete cells")
    a, b, c = points[faces.T]
    p, q, r = uv.astype(np.float64, copy=False).reshape(-1, 2)[faces.T]
    e, f = b - a, c - a
    area2 = np.linalg.norm(np.cross(e, f), axis=1)
    if not (np.isfinite(area2) & (area2 > 0)).all():
        raise ValueError("Degenerate XYZ face")
    # Express both source edges in an orthonormal basis aligned with e.
    x = np.linalg.norm(e, axis=1)
    y = np.sum(e * f, axis=1) / x
    z = area2 / x
    j0 = pitch * (q - p) / x[:, None]
    j1 = (pitch * (r - p) - j0 * y[:, None]) / z[:, None]
    jac = np.stack((j0, j1), axis=-1)
    stretches = np.linalg.svd(jac, compute_uv=False)
    error = np.abs(stretches - 1).max(axis=1)
    bad = np.linalg.det(jac) <= 0
    return {
        "triangles": len(faces),
        "nonpositive": int(bad.sum()),
        "over_1pct": int(((stretches[:, 0] > 1.01) | (stretches[:, 1] < 0.99)).sum()),
        "p50": float(np.quantile(error, 0.50)),
        "p95": float(np.quantile(error, 0.95)),
        "p99": float(np.quantile(error, 0.99)),
        "max": float(error.max()),
        "min_stretch": float(stretches.min()),
        "max_stretch": float(stretches.max()),
    }


def profile(source: Path, steps: list[int] | None) -> dict:
    for name, expected in SHA256.items():
        if digest(source / name) != expected:
            raise ValueError(f"{name} differs from ScrollPrize/villa {REVISION}")
    config = json.loads((source / PROFILE).read_text())
    config["args"]["flatten_output_step"] = 1.0
    if steps is not None:
        if len(steps) != len(config["stages"]) or min(steps) < 1:
            raise ValueError("Expected one positive step count per stage")
        for stage, count in zip(config["stages"], steps, strict=True):
            stage["steps"] = count
    for stage in config["stages"]:
        stage["args"].update(
            compile_flatten=False,
            compile_flatten_combined=False,
            fused_flatten_adam_clamp=False,
        )
    return config


def solve(
    xyz: np.ndarray, mask: np.ndarray, pitch: float, config: dict
) -> tuple[np.ndarray, dict]:
    import fit_data
    import model
    import optimizer
    import torch

    validate(xyz, mask, pitch)
    torch.set_num_threads(1)
    # Center before casting to preserve subvoxel differences in float32.
    source = torch.tensor((xyz - xyz[mask][0]) / pitch, dtype=torch.float32)
    valid = torch.tensor(mask, dtype=torch.bool)
    stages = optimizer.load_stages_cfg(config, init_mode=None)
    chart = model.Model3D.from_flatten_tifxyz_crop(
        source,
        valid,
        device=torch.device("cpu"),
        mesh_step=1.0,
        winding_step=25,
        subsample_mesh=4,
        subsample_winding=4,
        flatten_filter_source_angles=False,
        flatten_direction="forward",
        flatten_output_margin=0.0,
        flatten_output_step=1.0,
        flatten_initial_uv_rescale=True,
    )
    # Lasagna's flatten-only path carries a volume descriptor without CT channels.
    data = fit_data.FitData3D(
        cos=None,
        grad_mag=None,
        nx=None,
        ny=None,
        pred_dt=None,
        corr_points=None,
        winding_volume=None,
        origin_fullres=(0.0, 0.0, 0.0),
        spacing=(1.0, 1.0, 1.0),
        channel_spacing=None,
        _vol_size=(1, 1, 1),
        sparse_caches=None,
    )
    start = time.perf_counter()
    optimizer.optimize(
        model=chart,
        data=data,
        stages=stages,
        snapshot_interval=0,
        snapshot_fn=lambda **_: None,
        progress_fn=None,
        ensure_data_fn=None,
        seed_xyz=None,
        out_dir=None,
    )
    elapsed = time.perf_counter() - start
    cells = valid[:-1, :-1] & valid[1:, 1:] & valid[1:, :-1] & valid[:-1, 1:]
    if not torch.equal(valid, chart.flatten_source_valid) or not torch.equal(
        cells, chart.flatten_source_cell_valid
    ):
        raise RuntimeError("Lasagna changed material support")
    if not torch.equal(source[valid], chart.flatten_source_xyz[valid]):
        raise RuntimeError("Lasagna changed material XYZ")
    uv = chart.flatten_map().detach().numpy()[..., ::-1].copy()
    return uv, {"optimizer_seconds": elapsed, "torch": torch.__version__}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lasagna", type=Path)
    parser.add_argument("crop", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, nargs=3)
    parser.add_argument("--pitch-um", type=float, default=8.64)
    args = parser.parse_args()
    source = args.lasagna.resolve()
    config = profile(source, args.steps)
    xyz = np.load(args.crop / "xyz.npy")
    mask = np.load(args.crop / "mask.npy")
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(source))
    uv, metadata = solve(xyz, mask, args.pitch_um, config)
    stats = score(xyz, mask, uv, args.pitch_um)
    np.save(args.output / "uv.npy", uv)
    stats.update(
        metadata,
        pitch_um=args.pitch_um,
        revision=REVISION,
        config=config,
        input_sha256={
            name: digest(args.crop / name) for name in ("xyz.npy", "mask.npy")
        },
        uv_sha256=digest(args.output / "uv.npy"),
    )
    (args.output / "stats.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
