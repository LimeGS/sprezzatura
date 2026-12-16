"""Physical BF16 batches, fixed validation windows and recoverable V2 snapshots."""

import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.utils.data import DataLoader

from .data import collate
from .export import load, save, sha
from .model import Fiber9Q
from .train import configure, lr_at, transfer
from .v2_data import train_dataset
from .v2_eval import evaluate
from .v2_loss import DEFAULTS, objective


def config():
    """Fix the reference horizon independently of any user pause."""
    v1 = json.loads((Path(__file__).parents[1] / "configs/study.json").read_text())
    return {
        **{
            k: v1[k]
            for k in ("model", "steps", "seed", "lr", "decay", "clip", "workers")
        },
        "experiment": "fiber9q-v2-bf16",
        "side": 96,
        "batch": 2,
        "valid_side": 64,
        "save_every": 250,
        "valid_every": 500,
        "log_every": 100,
        "loss": dict(DEFAULTS),
    }


def atomic_json(path, obj):
    """Publish small pointers last. Checkpoints remain independently discoverable."""
    text = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        f.write(text + "\n")
    Path(f.name).replace(path)


def protocol(cohort, cfg, windows):
    tree = Path(__file__).parents[1]
    files = sorted([*tree.glob("fiber9q/*.py"), *tree.glob("fiber9/*.py")])
    code = {str(f.relative_to(tree)): sha(f) for f in files}
    return {
        "training": cfg,
        "cohort": cohort.fingerprint,
        "windows": [b["window"] for b in windows],
        "code": hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest(),
    }


def _entry(file, digest, state):
    validation = state["validation"]
    return {
        "step": state["step"],
        "file": file,
        "sha256": digest,
        "score": validation["score"] if validation else None,
    }


def _best(entry, previous):
    if entry["score"] is None:
        return previous
    if previous is None or entry["score"] > previous["score"]:
        return entry
    return previous


def restore(root, entry, policy, device="cpu"):
    file = entry["file"]
    if Path(file).name != file:
        raise ValueError("invalid checkpoint name")
    model, state = load(root / "checkpoints" / file, entry["sha256"], device)
    if (
        state.get("protocol") != policy
        or state["training"] != policy["training"]
        or state["cohort"] != policy["cohort"]
        or state["config"] != policy["training"]["model"]
        or state["layers"]
        or state["teacher"] is not None
        or state["step"] != entry["step"]
        or state["next_patch"] != state["step"] * policy["training"]["batch"]
        or ("score" in entry and _entry(file, entry["sha256"], state) != entry)
    ):
        raise ValueError("incompatible V2 checkpoint protocol")
    return model, state


def _recover(root, policy, device):
    directory = root / "checkpoints"
    candidates = sorted(directory.glob("*.pt"), reverse=True)
    for f in candidates:
        receipt = f.with_suffix(".sha256")
        fields = (
            receipt.read_text(errors="replace").split() if receipt.is_file() else []
        )
        if len(fields) != 2 or fields[1] != f.name or fields[0] != sha(f):
            print("Skipping incomplete checkpoint", f.name, flush=True)
            continue
        entry = {"file": f.name, "step": int(f.name.split("-")[0]), "sha256": fields[0]}
        model, state = restore(root, entry, policy, device)
        last = _entry(f.name, fields[0], state)
        ranked = list(state["earlier_validations"])
        if last["score"] is not None:
            ranked.append(last)
        best = None
        for candidate in sorted(ranked, key=lambda item: -item["score"]):
            if candidate != last:
                path = directory / candidate["file"]
                if not path.is_file() or sha(path) != candidate["sha256"]:
                    print("Skipping damaged selection candidate", path.name, flush=True)
                    continue
                restore(root, candidate, policy)
            best = candidate
            break
        return model, state, last, best
    if candidates or (root / "last.json").exists() or (root / "best.json").exists():
        raise RuntimeError("No intact V2 checkpoint. Refusing to restart in this run.")
    return Fiber9Q(policy["training"]["model"]).to(device), None, None, None


def _publish(root, last, best):
    if last:
        atomic_json(root / "last.json", last)
    if best or (root / "best.json").exists():
        atomic_json(root / "best.json", best)


def _snapshot(root, state):
    f = root / "checkpoints" / f"{state['step']:06d}-{time.time_ns()}.pt"
    digest = save(f, state)
    if digest != sha(f):
        raise OSError("checkpoint readback failed")
    last = _entry(f.name, digest, state)
    best = _best(last, state["previous_best"])
    _publish(root, last, best)
    return last, best


def _optimizer(model, cfg, cuda):
    return torch.optim.AdamW(
        [
            {
                "params": [p for p in model.parameters() if p.ndim > 1],
                "weight_decay": cfg["decay"],
            },
            {
                "params": [p for p in model.parameters() if p.ndim == 1],
                "weight_decay": 0.0,
            },
        ],
        lr=cfg["lr"],
        fused=cuda,
    )


def _loader(cohort, cfg, start, count, cuda):
    data = train_dataset(cohort, count, cfg["side"], seed=cfg["seed"], start=start)
    workers = cfg["workers"]
    shm = Path("/dev/shm")
    # A dense training target costs about 33 B/voxel before sparse padding.
    if (
        workers
        and shm.exists()
        and shutil.disk_usage(shm).free
        < (2 * workers + 2) * cfg["batch"] * cfg["side"] ** 3 * 44
    ):
        print("Low shared memory. Loading patches in the main process.", flush=True)
        workers = 0
    return DataLoader(
        data,
        batch_size=cfg["batch"],
        num_workers=workers,
        pin_memory=cuda,
        shuffle=False,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )


def _step(model, opt, cfg, batch, step):
    lr = lr_at(cfg["lr"], step, cfg["steps"])
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    activations = []
    y = model(batch["ct"], ranges=activations)
    value, stats = objective(y, batch, cfg["loss"], activations=activations)
    value.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), cfg["clip"], error_if_nonfinite=True
    )
    if not torch.isfinite(value.detach()):
        raise FloatingPointError("non-finite V2 loss")
    opt.step()
    return {
        **stats,
        "grad": norm.detach(),
        "directed_share": (batch["sample_kind"] == 1).float().mean(),
        "difficult_share": (batch["sample_kind"] == 2).float().mean(),
        "negative_coverage": (batch["edge_sign"] < 0).any(1).float().mean(),
    }


def _report(step, total, stats):
    print(
        f"{step}/{total}   loss {stats['loss']:.4f}   grad {stats['grad']:.3f}"
        f"   neg/patch {stats['negative_edges']:.2f}   patches with neg {stats['negative_coverage']:.1%}"
        f"   {stats['ms_per_step']:.1f} ms/step",
        flush=True,
    )


def fit(cohort, cfg, root, device, *, until=None, windows=None):
    """Resume the latest intact update. Select only scheduled S1A checkpoints."""
    end = cfg["steps"] if until is None else until
    if not (
        1 <= end <= cfg["steps"]
        and cfg["batch"] >= 1
        and cfg["lr"] > 0
        and cfg["clip"] > 0
        and min(cfg["log_every"], cfg["valid_every"], cfg["save_every"]) > 0
    ):
        raise ValueError("invalid training interval")
    if cfg["loss"]["pu_weight"] <= 0:
        raise ValueError("This V2 recipe requires positive-unlabeled supervision")
    cuda = device.startswith("cuda")
    configure(cfg["seed"])
    if windows is None:
        windows = list(cohort.windows("validation", cfg["valid_side"]))
    if not windows or any(
        b["window"]["split"] != "validation"
        or b["window"]["patch"] != cfg["valid_side"]
        for b in windows
    ):
        raise ValueError("expected fixed validation windows")
    policy = protocol(cohort, cfg, windows)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "protocol.json"
    if marker.exists():
        if json.loads(marker.read_text()) != policy:
            raise ValueError("V2 protocol differs. Use a separate run.")
    else:
        if any(root.iterdir()):
            raise ValueError("missing V2 protocol in nonempty run")
        atomic_json(marker, policy)
    directory = root / "checkpoints"
    directory.mkdir(exist_ok=True)
    model, state, last, best = _recover(root, policy, device)
    model.check_side(cfg["side"])
    model.check_side(cfg["valid_side"])
    _publish(root, last, best)
    first = last["step"] if last else 0
    print(
        f"V2 BF16   {cfg['side']}³   batch {cfg['batch']}   restored {first}   limit {end}",
        flush=True,
    )
    if first >= end:
        return last, best
    opt = _optimizer(model, cfg, cuda)
    elapsed = 0.0
    ranked = []
    if state:
        ranked = list(state["earlier_validations"])
        if last["score"] is not None:
            ranked.append(last)
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if cuda:
            if state["cuda_rng"] is None:
                raise ValueError("missing CUDA RNG")
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        elapsed = state["seconds"]
        del state
    batch_size = cfg["batch"]
    loader = _loader(cohort, cfg, first * batch_size, (end - first) * batch_size, cuda)
    model.train()
    totals = {}
    records = []
    t0 = time.perf_counter()
    start = first
    for step, cpu in enumerate(loader, first + 1):
        current = _step(model, opt, cfg, transfer(cpu, device), step)
        for name, v in current.items():
            totals[name] = totals.get(name, 0.0) + v.detach()
        valid = step % cfg["valid_every"] == 0 or step == cfg["steps"]
        snapshot = valid or step % cfg["save_every"] == 0 or step == end
        if step % cfg["log_every"] and not snapshot:
            continue
        if cuda:
            torch.cuda.synchronize(device)
        duration = time.perf_counter() - t0
        elapsed += duration
        n = step - start
        metrics = {k: v.item() / n for k, v in totals.items()}
        metrics.update(
            step=step,
            updates=n,
            ms_per_step=1000 * duration / n,
            lr=lr_at(cfg["lr"], step, cfg["steps"]),
        )
        _report(step, cfg["steps"], metrics)
        records.append(metrics)
        totals = {}
        start = step
        if snapshot:
            report = evaluate(model, windows) if valid else None
            if report is not None:
                if not math.isfinite(report["score"]):
                    raise FloatingPointError("invalid selection score")
                print(
                    f"S1A   step {step}   score {report['score']:.5f}",
                    report["macro"],
                    flush=True,
                )
            last, best = _snapshot(
                root,
                {
                    "step": step,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device) if cuda else None,
                    "config": model.config,
                    "protocol": policy,
                    "cohort": cohort.fingerprint,
                    "training": cfg,
                    "next_patch": step * batch_size,
                    "seconds": elapsed,
                    "parent": last["sha256"] if last else None,
                    "teacher": None,
                    "layers": {},
                    "loss": cfg["loss"],
                    "mix": 0.0,
                    "validation": report,
                    "previous_best": best,
                    "earlier_validations": ranked,
                    "training_intervals": records,
                },
            )
            atomic_json(
                directory / Path(last["file"]).with_suffix(".json"),
                {**last, "training_intervals": records, "validation": report},
            )
            print(
                "Saved",
                last["file"],
                "best",
                best["step"] if best else "pending",
                flush=True,
            )
            if valid:
                ranked.append(last)
            records = []
        t0 = time.perf_counter()
    if not last or last["step"] != end:
        raise RuntimeError("incomplete data stream")
    return last, best
