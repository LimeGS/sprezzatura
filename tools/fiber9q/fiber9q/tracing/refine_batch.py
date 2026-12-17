"""Physical batch scaling on real S1A tiles, isolated from native trace timing."""

import gc
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch
from fiber9.prepare import save_json, sha256
from torch.nn import functional as F

from ..data import Cohort
from ..model import DEFAULT
from . import trace_ckpts
from .ablation_export import _check_side
from .run import digest, protocol
from .trace_ckpts import Candidate

_SIDE = 264
_HALO = 16
_BATCHES = (1, 2, 4, 8)
_REPEATS = 3
_LAYOUT = torch.channels_last_3d
_LIMIT = 2**31 - 1


def _input(root: Path, row: dict) -> torch.Tensor:
    """The first tile in the native half-open partition, with mirrored CT."""
    if (row["split"], row["scroll"], row["voxel_size_um"]) != ("validation", "s1a", 9):
        raise ValueError("Expected a 9 µm validation CT")
    path = root / row["ct"]
    if sha256(path) != row["ct_sha256"]:
        raise ValueError("Changed CT")
    ct = np.load(path, mmap_mode="r", allow_pickle=False)
    if (
        ct.ndim != 3
        or ct.dtype != np.uint8
        or list(ct.shape) != row["shape"]
        or min(ct.shape) < 2
    ):
        raise ValueError("Invalid CT")
    indices = []
    for n in ct.shape:
        # C++ integer division truncates towards zero when the core exceeds n.
        origin = min(0, int((n - (_SIDE - 2 * _HALO)) / 2)) - _HALO
        period = 2 * (n - 1)
        i = (origin + np.arange(_SIDE)) % period
        indices.append(np.minimum(i, period - i))
    a = ct[np.ix_(*indices)]
    mean, scale = np.float32(a.mean()), np.float32(max(10.0, a.std()))
    return torch.from_numpy((a.astype(np.float32) - mean) / scale).bfloat16()


def _by_channel(x, group, factor, fn):
    """Keep the full physical batch. Split only independent channels/groups
    if an FP32 resize or group norm tensor would exceed signed int indexing.
    """
    if x.numel() * factor**3 <= _LIMIT:
        return fn(x.float(), 0, x.size(1)).to(torch.bfloat16, memory_format=_LAYOUT)
    unit = x.numel() // x.size(1) * group * factor**3
    width = (_LIMIT // unit) * group
    if not width or x.size(1) % group:
        raise ValueError("Invalid independent channel count")
    shape = (*x.shape[:2], *(n * factor for n in x.shape[2:]))
    out = torch.empty(
        shape, device=x.device, dtype=torch.bfloat16, memory_format=_LAYOUT
    )
    for i in range(0, x.size(1), width):
        j = min(i + width, x.size(1))
        part = x[:, i:j].to(torch.float32, memory_format=_LAYOUT)
        out[:, i:j].copy_(fn(part, i, j))
    return out


def _presence(model, x):
    """PyTorch inference path with FP32 group norm, resize and projection.

    The training graph uses FP64 reference moments and a smaller spatial
    limit. Compare physical batches to this same PyTorch path at batch one.
    """
    live = {"input": x}
    uses = model.uses.copy()

    def take(name):
        uses[name] -= 1
        return live[name] if uses[name] else live.pop(name)

    for op in model.ops:
        name, kind = op["id"], op["op"]
        x = take(op["src"])
        if kind == "conv":
            y = model.affines[name](x)
        elif kind == "norm":
            norm = model.norms[name]
            group = norm.num_channels // norm.num_groups

            def normalize(part, i, j, norm=norm, group=group, act=op["act"]):
                out = F.group_norm(
                    part, (j - i) // group, norm.weight[i:j], norm.bias[i:j], norm.eps
                )
                return F.silu(out, inplace=True) if act == "silu" else out

            y = _by_channel(x, group, 1, normalize)
        elif kind == "resize":
            y = _by_channel(
                x,
                1,
                2,
                lambda a, i, j: F.interpolate(
                    a, scale_factor=2, mode="trilinear", align_corners=False
                ),
            )
        elif kind == "add":
            y = x + take(op["skip"])
        elif kind == "head":
            return model.head(x.float())[:, :3].softmax(1)
        else:
            raise ValueError("Unexpected V2 operation")
        live[name] = y
        del x, y
    raise ValueError("Missing V2 projection")


def _load(candidate, cohort):
    root = candidate.path.parent.parent
    entry = {
        "file": candidate.path.name,
        "sha256": candidate.sha256,
        "step": candidate.step,
        "score": candidate.score,
    }
    verified, model, _ = trace_ckpts._restore(
        root, trace_ckpts._policy(cohort, root), entry
    )
    if verified != candidate or model.config != DEFAULT:
        raise ValueError("Unexpected V2 model")
    model.eval().to(device="cuda", memory_format=_LAYOUT)
    model.affines.bfloat16()
    return model


def _inputs(cohort, rows):
    tiles = torch.stack([_input(cohort.manifest.parent, r) for r in rows])
    return tiles[:, None].to(device="cuda", memory_format=_LAYOUT)


def _maps(model, inputs, batch):
    """Transfer only outside the timed loop, retaining no CUDA references."""
    for x in inputs.split(batch):
        yield from _presence(model, x).cpu().unbind()


def _classes(a):
    # Three-way argmax. Keep the first maximum, also on exact BF16 ties.
    background, vertical, horizontal = a
    return np.where(
        horizontal > np.maximum(background, vertical),
        np.uint8(2),
        (vertical > background).astype(np.uint8),
    )


def _parity(reference, actual):
    total = 0
    mismatch = 0
    maximum = error = 0.0
    for ref, out in zip(reference, actual, strict=True):
        a, b = ref.numpy(), out.numpy()
        if (
            len(a) != 3
            or a.shape != b.shape
            or not (np.isfinite(a).all() and np.isfinite(b).all())
        ):
            raise ValueError("Invalid batch probability maps")
        diff = np.abs(a[1:] - b[1:])
        maximum = max(maximum, float(diff.max()))
        error += float(diff.sum(dtype=np.float64))
        mismatch += np.count_nonzero(_classes(a) != _classes(b))
        total += a[0].size
    return {
        "presence_mae": error / (2 * total),
        "presence_max_abs": maximum,
        "class_disagreement": float(mismatch) / total,
    }


def _measure(model, inputs, batch):
    # All eight inputs stay resident for every batch size. Never pad a batch.
    tiles = inputs.split(batch)
    if any(x.size(0) != batch for x in tiles):
        raise ValueError("Incomplete batch")
    _presence(model, tiles[0])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    events = []
    for _ in range(_REPEATS):
        for x in tiles:
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            _presence(model, x)
            end.record()
            events.append((start, end))
    torch.cuda.synchronize()
    samples = [s.elapsed_time(e) for s, e in events]
    if not all(0 < t < math.inf for t in samples):
        raise ValueError("Invalid CUDA timing")
    mean_ms = statistics.mean(samples) / batch
    return {
        "batch": batch,
        "status": "ok",
        "samples_ms": samples,
        "median_ms": statistics.median(samples),
        "ms_per_window": mean_ms,
        "windows_s": 1000 / mean_ms,
        "mvox_s": _SIDE**3 / (1000 * mean_ms),
        "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }


def _unavailable(exc):
    text = str(exc).lower()
    if isinstance(exc, torch.cuda.OutOfMemoryError) or any(
        x in text
        for x in (
            "cuda out of memory",
            "cudnn_status_alloc_failed",
            "cublas_status_alloc_failed",
        )
    ):
        return "oom"
    if any(
        x in text
        for x in (
            "cudnn_status_not_supported",
            "was unable to find an engine to execute this computation",
            "canuse32bitindexmath",
            "32-bit index math",
            "output.numel() <= std::numeric_limits<int32_t>::max()",
        )
    ):
        return "unsupported"
    return None


def _cached(path, spec):
    try:
        doc = json.loads(path.read_text())
        if doc.pop("sha256") == digest(doc) and doc["protocol"] == spec:
            return {r["batch"]: r for r in doc["rows"] if r["status"] == "ok"}
    except (FileNotFoundError, TypeError, KeyError, ValueError, AttributeError):
        pass
    return {}


@torch.inference_mode()
def benchmark(candidate: Candidate, cohort: Cohort, folder: Path) -> dict:
    """Save successful physical-batch measurements and retry incomplete ones."""
    if candidate.step != 6000 or candidate.label != "V2-006000":
        raise ValueError("Expected V2-006000")
    _check_side(_SIDE)
    rows = cohort.splits["validation"]
    if len(rows) != 8 or len({r["id"] for r in rows}) != 8:
        raise ValueError("Expected eight distinct S1A inputs")
    p = protocol(cohort, "cuda")
    spec = {
        "schema": "fiber9q-batch-1",
        "revision": p["revision"],
        "hardware": p["hardware"],
        "cohort": cohort.fingerprint,
        "checkpoint": candidate.sha256,
        "inputs": p["validation"],
        "sampling": "first tile of each S1A cube, all eight resident",
        "side": _SIDE,
        "halo": _HALO,
        "repeats": _REPEATS,
        "warmup_batches": 1,
        "backend": "PyTorch CUDA BF16 channels_last_3d, FP32 norm, resize and head",
        "timing": "GPU network + three-class softmax, no CT transfer, traces or scoring",
        "parity": "all V/H probabilities and three-class argmax vs same PyTorch batch 1",
    }
    path = Path(folder) / "batch.json"
    done = _cached(path, spec)
    print(
        "Batch físico · PyTorch CUDA BF16 · tiempos de red y softmax · 264³", flush=True
    )
    report = {"protocol": spec, "rows": []}
    model = inputs = reference = None
    try:
        with torch.backends.cudnn.flags(
            enabled=True, benchmark=False, deterministic=False, allow_tf32=False
        ):
            for batch in _BATCHES:
                row = done.get(batch)
                if row is None:
                    print(f"  Midiendo batch físico {batch}…", flush=True)
                    gc.collect()
                    torch.cuda.empty_cache()
                    try:
                        if model is None:
                            model = _load(candidate, cohort)
                        if inputs is None:
                            inputs = _inputs(cohort, rows)
                        row = _measure(model, inputs, batch)
                        if reference is None:
                            reference = list(_maps(model, inputs, 1))
                        row.update(_parity(reference, _maps(model, inputs, batch)))
                    except RuntimeError as exc:
                        status = _unavailable(exc)
                        if not status:
                            raise
                        row = {
                            "batch": batch,
                            "status": status,
                            "reason": str(exc)[:500],
                        }
                    done[batch] = row
                    saved = {"protocol": spec, "rows": [done[k] for k in sorted(done)]}
                    save_json(path, {**saved, "sha256": digest(saved)})
                report["rows"].append(row)
                if row["status"] == "ok":
                    print(
                        f"  B{batch} · {row['ms_per_window']:.2f} ms/ventana · {row['windows_s']:.2f} ventanas/s · VRAM asignada/reservada {row['allocated_gib']:.2f}/{row['reserved_gib']:.2f} GiB · MAE V/H {row['presence_mae']:.6f} · cambio de clase {row['class_disagreement']:.4%}",
                        flush=True,
                    )
                else:
                    print(f"  B{batch} · {row['status']} · {row['reason']}", flush=True)
    finally:
        del model, inputs, reference
        gc.collect()
        torch.cuda.empty_cache()
    return report
