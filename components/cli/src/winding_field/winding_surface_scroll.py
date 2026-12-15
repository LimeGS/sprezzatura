"""Whole-scroll winding-surface inference on one global window grid, reduced on the GPU.

Each field tile of a scroll plan used to run the model on its own windows (192 voxels,
stride 128) at CT resolution and to write every window as a compressed archive of the
full-resolution maps, including a 32-channel embedding (about 0.5 GB per window). The
field only ever reads those maps at its own nodes, every ``ratio``-th CT voxel.

Here the plan's supported tiles share one window grid anchored on the field lattice. The
GPU orients each window's normals to its phase gradient exactly as the per-tile path
does, then keeps only the field nodes: probability, oriented normals, phase, the
full-resolution phase gradient, the feather weight and the embedding. Field observations
at the nodes are therefore the per-tile path's values for the same windows. A window
grid of the whole scroll is synchronised once (Z2 signs) and published as a
``winding-tiles-v1`` manifest with ``tile_signs``; each field tile imports the windows
that touch it.

Windows are batched, the forward pass can use channels_last and ``torch.compile``,
windows of pure air (all ``invalid_value``, or no sample above ``air_max``) skip the
model, and shards of the window list run on separate GPUs.
"""

from __future__ import annotations

import concurrent.futures
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np

from .util import atomic_json, file_sha

SCHEMA = "winding-surface-scroll-v1"
RECIPE = "atlas-winding-scroll-reduced-v1"
DEFAULT_WINDOW = 192
DEFAULT_OVERLAP = 32
DEFAULT_BATCH = 2
ROOT = "winding-surface"
EMPTY_TILE_KEYS = ("surface_prob", "normal_xyz", "phase", "grad_phi_xyz", "feather", "embedding")


# --- window grid -----------------------------------------------------------------------


def _axis_starts(first, last, window, stride, ratio, extent):
    """Lattice starts of windows whose field nodes cover ``first..last`` on one axis."""
    width = min(window, (extent - first) // ratio * ratio)
    if width < 2 * ratio:
        raise ValueError("CT ends less than two field nodes after the plan's first node")
    starts = [first]
    while starts[-1] + width - ratio < last:
        nxt = starts[-1] + stride
        if nxt + width > extent:
            nxt = first + (extent - width - first) // ratio * ratio
            if nxt <= starts[-1]:
                break
        starts.append(nxt)
    return starts, width


def window_grid(boxes, ratio, window, overlap, volume_shape):
    """Windows (CT voxels, ZYX) of one grid covering every field node of ``boxes``.

    ``boxes`` are the plan's tile ROIs ``[z0, z1, y0, y1, x0, x1]`` (exclusive upper
    bounds) whose lower corners lie on the field lattice. Window starts stay on that
    lattice, so every ``ratio``-th voxel of a window is a field node. Only windows that
    touch a box are kept.
    """
    ratio, window, overlap = int(ratio), int(window), int(overlap)
    stride = window - overlap
    if ratio < 1 or window % ratio or stride <= 0 or stride % ratio or overlap < ratio:
        raise ValueError(
            "winding window and stride must be multiples of the field/CT ratio, with at "
            "least one shared field node"
        )
    boxes = [np.asarray(b, dtype=np.int64) for b in boxes]
    if not boxes:
        raise ValueError("no supported tile to infer")
    axes = []
    for a in range(3):
        first = int(min(b[2 * a] for b in boxes))
        last = int(max(b[2 * a + 1] for b in boxes)) - 1
        axes.append(_axis_starts(first, last, window, stride, ratio, int(volume_shape[a])))
    windows = []
    for key in itertools.product(*(range(len(s)) for s, _ in axes)):
        lo = [axes[a][0][k] for a, k in enumerate(key)]
        shape = [axes[a][1] for a in range(3)]
        hi = [lo[a] + shape[a] for a in range(3)]
        if not any(all(lo[a] < b[2 * a + 1] and hi[a] > b[2 * a] for a in range(3)) for b in boxes):
            continue
        windows.append(dict(id="w" + "_".join(f"{k:04d}" for k in key), lo_zyx=lo, shape_zyx=shape))
    return windows


# --- GPU reduction ---------------------------------------------------------------------


_FEATHER: dict[tuple[int, ...], np.ndarray] = {}


def _feather(shape):
    from winding_surface_observations import tile_feather_weights

    key = tuple(int(v) for v in shape)
    if key not in _FEATHER:
        _FEATHER[key] = tile_feather_weights(key)
    return _FEATHER[key]


def _smooth(volume):
    """scipy.ndimage.gaussian_filter(sigma=1, mode="nearest") over the three axes."""
    import torch
    import torch.nn.functional as F

    radius = 4  # int(truncate 4.0 * sigma + 0.5)
    x = torch.arange(-radius, radius + 1, dtype=volume.dtype, device=volume.device)
    kernel = torch.exp(-0.5 * x * x)
    kernel = kernel / kernel.sum()
    out = volume[None, None]
    for axis in range(3):
        pad = [0] * 6
        pad[2 * (2 - axis)] = pad[2 * (2 - axis) + 1] = radius
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = 2 * radius + 1
        out = F.conv3d(F.pad(out, pad, mode="replicate"), kernel.reshape(shape))
    return out[0, 0]


def reduce_window(maps, index, ct, ratio, spacing_xyz, invalid=None):
    """Field-node arrays of one model window (``maps`` from ``forward_batch``).

    Matches ``winding_surface._prepare_inferred`` followed by ``_load_tile_arrays`` at
    every ``ratio``-th voxel: probability clipped and masked by ``invalid``, unit normals
    flipped toward the Gaussian-smoothed phase gradient (float64), the unsmoothed
    gradient, the full-window feather and the embedding upsampled as in ``predict``.
    """
    import torch
    import torch.nn.functional as F

    k = int(ratio)
    hx, hy, hz = (float(v) for v in spacing_xyz)
    prob = maps["surface_prob"][index].clamp(0.0, 1.0)
    if invalid is not None:
        ct_t = torch.as_tensor(np.asarray(ct), device=prob.device)
        prob = torch.where(ct_t != invalid, prob, torch.zeros_like(prob))
    phase32 = maps["phase"][index]
    phi = phase32.double()
    gz, gy, gx = torch.gradient(phi, spacing=[hz, hy, hx])
    smooth = torch.stack([_smooth(g) for g in (gx, gy, gz)], dim=-1)
    grad = torch.stack((gx, gy, gz), dim=-1)
    del gx, gy, gz, phi
    normal = maps["normal"][index].permute(1, 2, 3, 0).double()
    norms = normal.norm(dim=-1, keepdim=True)
    unit = torch.where(norms > 1e-8, normal / norms.clamp_min(1e-12), torch.zeros_like(normal))
    dot = (unit * smooth).sum(dim=-1)
    del smooth, normal
    fallback = 1.0 if float((prob.double().clamp_min(1e-3) * dot).sum()) >= 0.0 else -1.0
    sign = torch.where(
        dot.abs() > 1e-6,
        torch.where(dot >= 0.0, 1.0, -1.0).to(dot.dtype),
        torch.full_like(dot, fallback),
    )
    aligned = (unit * sign[..., None]).float()
    # Loading a per-tile archive orients its stored normals again (a no-op up to rounding).
    renorm = aligned.double()
    rn = renorm.norm(dim=-1, keepdim=True)
    aligned = torch.where(rn > 1e-8, renorm / rn.clamp_min(1e-12), torch.zeros_like(renorm)).float()
    node = (slice(None, None, k),) * 3
    emb = maps["embedding"][index : index + 1]
    padded = maps["padded_shape"]
    if tuple(emb.shape[2:]) != tuple(padded):
        from ._vendor.vesuvius.neural_tracing.winding_models.triton_kernels import (
            trilinear_upsample_3d,
        )

        emb = F.normalize(trilinear_upsample_3d(emb, padded), dim=1, eps=1e-6)
    shape = tuple(prob.shape)
    emb = emb[0][(slice(None),) + tuple(slice(0, n) for n in shape)][(slice(None),) + node]
    return dict(
        surface_prob=prob[node].float().cpu().numpy(),
        normal_xyz=aligned[node].cpu().numpy(),
        phase=phase32[node].float().cpu().numpy(),
        grad_phi_xyz=grad[node].cpu().numpy(),
        feather=np.ascontiguousarray(_feather(shape)[node]),
        embedding=emb.permute(1, 2, 3, 0).to(torch.float16).cpu().numpy(),
    )


def empty_window(shape, ratio, embed_dim):
    """Arrays of an air window: no surface, no gradient, the same feather."""
    k = int(ratio)
    nodes = tuple(-(-int(n) // k) for n in shape)
    return dict(
        surface_prob=np.zeros(nodes, np.float32),
        normal_xyz=np.zeros((*nodes, 3), np.float32),
        phase=np.zeros(nodes, np.float32),
        grad_phi_xyz=np.zeros((*nodes, 3), np.float64),
        feather=np.ascontiguousarray(_feather(shape)[(slice(None, None, k),) * 3]),
        embedding=np.zeros((*nodes, int(embed_dim)), np.float16),
    )


def is_air(ct, invalid=None, air_max=None):
    ct = np.asarray(ct)
    if invalid is not None and bool((ct == invalid).all()):
        return True
    return air_max is not None and float(ct.max()) <= float(air_max)


def _write(path, arrays):
    """Uncompressed archive (a few MB per window), written atomically; returns SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp.npz")
    try:
        with open(tmp, "wb") as handle:
            np.savez(handle, **arrays)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return file_sha(path)


# --- plan section ----------------------------------------------------------------------


def plan_section(
    output,
    grid,
    tiles,
    *,
    volume_shape,
    voxel_spacing_um,
    origin_xyz,
    frame,
    model_path=None,
    window=None,
    overlap=None,
    batch=None,
    invalid_value=None,
    air_max=None,
    compile_model=False,
):
    """The plan's description of its global window grid (written next to TILES.json)."""
    window = int(window or DEFAULT_WINDOW)
    overlap = DEFAULT_OVERLAP if overlap is None else int(overlap)
    ratio = int(grid["ratio"])
    windows = window_grid(
        [t["roi"] for t in tiles if t["supported"]], ratio, window, overlap, volume_shape
    )
    spacing = float(voxel_spacing_um)
    section = dict(
        schema=SCHEMA,
        recipe=RECIPE,
        ratio=ratio,
        window=window,
        overlap=overlap,
        batch=int(batch or DEFAULT_BATCH),
        compile=bool(compile_model),
        invalid_value=invalid_value,
        air_max=air_max,
        model_path=None if model_path is None else str(Path(model_path).resolve()),
        voxel_spacing_um=spacing,
        origin_xyz=[float(v) for v in origin_xyz],
        frame=frame,
        windows=windows,
    )
    root = Path(output) / ROOT
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / "PLAN.json", section)
    return root / "winding_tiles.json", len(windows)


def _section(root):
    path = Path(root) / ROOT / "PLAN.json"
    section = json.loads(path.read_bytes())
    if section.get("schema") != SCHEMA:
        raise ValueError("not a scroll winding-surface plan")
    return section


def _origin(section, window):
    spacing = section["voxel_spacing_um"]
    return [section["origin_xyz"][i] + window["lo_zyx"][2 - i] * spacing for i in range(3)]


# --- shard worker ----------------------------------------------------------------------


def _record_ok(record_path, tile_path):
    try:
        record = json.loads(record_path.read_bytes())
    except (OSError, ValueError):
        return False
    return tile_path.is_file() and file_sha(tile_path) == record.get("sha256")


def run_shard(root, shard, shards, *, volume, device="cuda", stop=None, log=print):
    """Infer this shard's windows (``windows[shard::shards]``); retained windows are kept."""
    import torch

    from .models import WindingSurfaceEncoder, checkpoint

    root = Path(root)
    section = _section(root)
    tiles_dir = root / ROOT / "tiles"
    ratio = section["ratio"]
    spacing = [section["voxel_spacing_um"]] * 3
    invalid = section.get("invalid_value")
    todo = [
        w
        for w in section["windows"][shard::shards]
        if not _record_ok(tiles_dir / f"{w['id']}.json", tiles_dir / f"{w['id']}.npz")
    ]
    if not todo:
        return dict(status="DONE", windows=0)
    ckpt = checkpoint(section.get("model_path"), True, prediction="winding-surface")
    encoder = WindingSurfaceEncoder(path=ckpt, device=device, offline=True)
    encoder.accelerate(channels_last=True, compile_model=section.get("compile", False))
    embed_dim = int(getattr(encoder.model, "embed_dim", 32))
    todo.sort(key=lambda w: tuple(w["shape_zyx"]))
    batches = []
    for _, group in itertools.groupby(todo, key=lambda w: tuple(w["shape_zyx"])):
        group = list(group)
        for i in range(0, len(group), section["batch"]):
            batches.append(group[i : i + section["batch"]])

    def read(batch):
        out = []
        for w in batch:
            lo = w["lo_zyx"]
            idx = [np.arange(lo[a], lo[a] + w["shape_zyx"][a]) for a in range(3)]
            out.append(volume.sample(idx))
        return out

    def store(w, arrays, ct):
        path = tiles_dir / f"{w['id']}.npz"
        sha = _write(path, arrays)
        atomic_json(
            tiles_dir / f"{w['id']}.json",
            dict(sha256=sha, ct_sha256=_ct_sha(ct), lo_zyx=w["lo_zyx"], shape_zyx=w["shape_zyx"]),
        )

    started, done, air = time.time(), 0, 0
    with (
        concurrent.futures.ThreadPoolExecutor(1) as reader,
        concurrent.futures.ThreadPoolExecutor(2) as writer,
    ):
        pending_read = reader.submit(read, batches[0])
        writes = []
        for b, batch in enumerate(batches):
            if stop and stop():
                break
            cts = pending_read.result()
            if b + 1 < len(batches):
                pending_read = reader.submit(read, batches[b + 1])
            live = [
                i for i, ct in enumerate(cts) if not is_air(ct, invalid, section.get("air_max"))
            ]
            maps = encoder.forward_batch([cts[i] for i in live]) if live else None
            for j, w in enumerate(batch):
                if j in live:
                    arrays = reduce_window(maps, live.index(j), cts[j], ratio, spacing, invalid)
                else:
                    arrays = empty_window(w["shape_zyx"], ratio, embed_dim)
                    air += 1
                writes.append(writer.submit(store, w, arrays, cts[j]))
            del maps
            done += len(batch)
            writes = [f for f in writes if not f.done() or f.result() is not None]
            if b % 25 == 0 or b + 1 == len(batches):
                rate = done / max(time.time() - started, 1e-9)
                log(
                    json.dumps(
                        dict(
                            shard=shard,
                            windows=done,
                            of=len(todo),
                            air=air,
                            windows_per_s=round(rate, 3),
                        )
                    )
                )
        for f in writes:
            f.result()
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()
    status = "DONE" if done == len(todo) else "PAUSED"
    return dict(status=status, windows=done, air=air, seconds=time.time() - started)


def _ct_sha(ct):
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(ct).tobytes()).hexdigest()


# --- publication -----------------------------------------------------------------------


def _orient_outward(entries, signs):
    """Turn the whole grid so phase increases away from the scroll axis (merge's radial_xy).

    The merge anchors each component with the radial flux of its field gradient; giving
    the manifest the same gauge means a scroll-mode merge has no tiles left to flip.
    """
    stats = []
    total_w, total_pos = 0.0, np.zeros(2)
    for entry in entries:
        with np.load(entry["path"]) as data:
            prob = np.asarray(data["surface_prob"], np.float64)
            grad = np.asarray(data["grad_phi_xyz"], np.float64)
        zyx = np.argwhere(prob > 0.0)
        if len(zyx) == 0:
            stats.append(None)
            continue
        w = prob[tuple(zyx.T)]
        g = grad[tuple(zyx.T)][:, :2]
        xy = zyx[:, ::-1][:, :2] * np.asarray(entry["spacing_xyz"][:2]) + entry["origin_xyz"][:2]
        stats.append((float(w.sum()), (w[:, None] * g).sum(0), float((w[:, None] * g * xy).sum())))
        total_w += float(w.sum())
        total_pos += (w[:, None] * xy).sum(0)
    if total_w <= 0.0:
        return signs, dict(applied=False, reason="no surface")
    center = total_pos / total_w
    flux = sum(
        s * (st[2] - float(np.dot(center, st[1]))) for s, st in zip(signs, stats) if st is not None
    )
    flip = -1 if flux < 0.0 else 1
    signs = [int(flip * s) for s in signs]
    return signs, dict(
        applied=True, center_xy=center.tolist(), flux_xy=float(flux), flipped=flip < 0
    )


def finalize(root):
    """Check every window, synchronise signs over the whole grid and publish the manifest."""
    from .models import WINDING_SURFACE_MODEL_SHA
    from .winding_surface import _synchronize_store

    root = Path(root)
    section = _section(root)
    manifest_path = root / ROOT / "winding_tiles.json"
    if manifest_path.exists():
        return manifest_path
    tiles_dir = root / ROOT / "tiles"
    spacing = section["voxel_spacing_um"] * section["ratio"]
    entries, rel = [], []
    for w in section["windows"]:
        path = tiles_dir / f"{w['id']}.npz"
        record = json.loads((tiles_dir / f"{w['id']}.json").read_bytes())
        if record["lo_zyx"] != w["lo_zyx"] or record["shape_zyx"] != w["shape_zyx"]:
            raise ValueError(f"window {w['id']} was inferred for another grid")
        nodes = [-(-n // section["ratio"]) for n in w["shape_zyx"]]
        entries.append(
            dict(
                id=w["id"],
                path=str(path),
                sha256=record["sha256"],
                origin_xyz=_origin(section, w),
                spacing_xyz=[spacing] * 3,
                shape_zyx=nodes,
            )
        )
        rel.append(f"tiles/{w['id']}.npz")
    signs, audit = _synchronize_store(entries)
    audit = {k: v for k, v in audit.items() if k != "tile_signs"}
    signs, audit["outward"] = _orient_outward(entries, signs)
    manifest = dict(
        schema="winding-tiles-v1",
        frame=section["frame"],
        voxel_um=spacing,
        spacing_xyz=[spacing] * 3,
        model=RECIPE,
        checkpoint_sha256=WINDING_SURFACE_MODEL_SHA,
        tiles=[
            {k: v for k, v in dict(e, path=r).items() if k != "spacing_xyz"}
            for e, r in zip(entries, rel)
        ],
        tile_signs=[int(s) for s in signs],
        sync=audit,
    )
    atomic_json(manifest_path, manifest)
    return manifest_path


def infer(root, *, gpus=None, executable=None, device="cuda", volume=None, cache=None, log=print):
    """Run every shard (one process per GPU) and publish the manifest."""
    root = Path(root)
    manifest = root / ROOT / "winding_tiles.json"
    if manifest.exists():
        return dict(status="READY", manifest=str(manifest))
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    if not gpus:
        if volume is None:
            raise ValueError("CPU scroll inference needs an open CT volume")
        result = run_shard(root, 0, 1, volume=volume, device=device, log=log)
        if result["status"] != "DONE":
            return result
    else:
        executable = list(executable or [sys.executable, "-m", "winding_field"])
        procs = []
        for i, gpu in enumerate(gpus):
            handle = open(logs / f"winding-surface-shard-{i:03d}.log", "ab")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            command = executable + [
                "scroll", "surface", str(root), "--shard", str(i), "--shards", str(len(gpus)),
            ]  # fmt: skip
            if cache:
                command += ["--cache", str(Path(cache).resolve())]
            procs.append(
                (
                    subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, env=env),
                    handle,
                )
            )
        failed = []
        for i, (proc, handle) in enumerate(procs):
            code = proc.wait()
            handle.close()
            if code:
                failed.append(i)
        if failed:
            return dict(status="FAILED", shards=failed, logs=str(logs))
    path = finalize(root)
    return dict(status="READY", manifest=str(path))


def windows_estimate(section):
    """Model voxels per kept field node, for reports."""
    per = section["window"] ** 3
    kept = (section["window"] - section["overlap"]) ** 3
    return dict(
        windows=len(section["windows"]),
        overlap_factor=round(per / kept, 3),
        model_voxels=int(sum(math.prod(w["shape_zyx"]) for w in section["windows"])),
    )
