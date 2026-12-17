"""B3 BF16 training. Only S5 supplies gradients. S1A supplies model selection."""

import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .. import v2
from ..data import Cohort, collate
from ..export import sha
from ..tracing.refine_maps import _mask
from ..train import configure, lr_at, transfer
from .data import train_dataset
from .loss import DEFAULTS, objective


def config() -> dict:
    """Keep the physical V2 batch and schedule. Add a full-resolution block."""
    cfg = v2.config()
    cfg["model"]["depths"] = [2, 2, 3, 3]
    return {
        **cfg,
        "experiment": "fiber9q-b3-bf16",
        "loss": dict(DEFAULTS),
        "trace_every": 1000,
    }


def protocol(cohort: Cohort, cfg: dict, windows) -> dict:
    """Bind the resume cursor to source, training configuration and validation views."""
    p = v2.protocol(cohort, cfg, windows)
    folder = Path(__file__).parent
    code = {f.name: sha(f) for f in folder.glob("*.py")}
    code["refine_maps"] = sha(folder.parent / "tracing/refine_maps.py")
    p["b3_code"] = hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest()
    return p


def _counts(probs: np.ndarray, sem: np.ndarray) -> dict:
    """Use the same tie policy and density as the full-volume presence control."""
    v, h = probs.reshape(2, -1)
    p = v + h
    if not np.isfinite(p).all():
        raise FloatingPointError("Nonfinite presence")
    n = max(1, p.size // 10)
    mask, _ = _mask(p, np.partition(p, -n)[-n], n)
    sem = sem.ravel()
    out = {}
    for name, family, correct in (("v", 1, v > h), ("h", 2, h > v)):
        out[name] = int(np.sum(sem == family))
        out[name + "_hit"] = int(np.sum(mask & correct & (sem == family)))
    out["share"] = float(np.mean(p >= 0.5))
    return out


@torch.inference_mode()
def evaluate(model, windows) -> dict:
    """A lightweight top-decile probe. Overlapping views count separately here."""
    device = next(model.parameters()).device
    mode = model.training
    rows = []
    try:
        model.eval()
        for batch in windows:
            p = model(batch["ct"].to(device))[:, :3].float().softmax(dim=1)
            rows.append(_counts(p[0, 1:].cpu().numpy(), batch["semantic"].numpy()))
    finally:
        model.train(mode)
    totals = {k: sum(r[k] for r in rows) for k in ("v", "v_hit", "h", "h_hit")}
    support = totals["v"] + totals["h"]
    if not support:
        raise ValueError("No known human V/H sites on validation views")
    return {
        "score": (totals["v_hit"] + totals["h_hit"]) / support,
        "predicted_share": sum(r["share"] for r in rows) / len(rows),
        "totals": totals,
        "views": rows,
    }


def _loader(cohort, cfg, first, end, cuda):
    batch = cfg["batch"]
    data = train_dataset(
        cohort,
        (end - first) * batch,
        cfg["side"],
        seed=cfg["seed"],
        start=first * batch,
    )
    workers = cfg["workers"]
    shm = Path("/dev/shm")
    if (
        workers
        and shm.exists()
        and shutil.disk_usage(shm).free
        < ((2 * workers + 2) * batch * cfg["side"] ** 3 * 44)
    ):
        print("Memoria compartida limitada. Carga en el proceso principal.")
        workers = 0
    return DataLoader(
        data,
        batch_size=batch,
        num_workers=workers,
        pin_memory=cuda,
        shuffle=False,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )


def _step(model, opt, cfg, batch, step):
    for group in opt.param_groups:
        group["lr"] = lr_at(cfg["lr"], step, cfg["steps"])
    opt.zero_grad(set_to_none=True)
    ranges = []
    y = model(batch["ct"], ranges=ranges)
    loss, stats = objective(y, batch, cfg["loss"], activations=ranges)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), cfg["clip"], error_if_nonfinite=True
    )
    if not torch.isfinite(loss.detach()):
        raise FloatingPointError("B3 nonfinite objective")
    opt.step()
    stats["grad"] = norm.detach()
    for kind, label in enumerate(("ordinary", "links", "difficult", "parallel")):
        stats[label + "_share"] = (batch["sample_kind"] == kind).float().mean()
    return stats


def _report(metrics, end):
    s, ms = metrics["step"], metrics["ms_per_step"]
    print(
        f"{s:5d}/{end}  loss {metrics['loss']:.4f}  grad {metrics['grad']:.3f}"
        f"  ranking {metrics['density_rank']:.3f}  cresta {metrics['crest']:.3f}"
        f"  pérdida de enlace {metrics['weak_link']:.3f}  paralelas {metrics['parallel_share']:.0%}"
        f"  pares revisados/parche {metrics['rank_pairs']:.1f}"
        f"  {ms:.1f} ms/paso  resta ≈{(end - s) * ms / 60000:.1f} min de pasos",
        flush=True,
    )


def fit(
    cohort: Cohort, cfg: dict, root: Path, device: str, *, until=None, windows=None
):
    """Use the V2 digest checks and checkpoint format with a distinct B3 policy."""
    end = cfg["steps"] if until is None else until
    if not (
        cfg["experiment"] == "fiber9q-b3-bf16"
        and 1 <= end <= cfg["steps"]
        and min(
            cfg[k]
            for k in ("valid_every", "save_every", "log_every", "batch", "lr", "clip")
        )
        > 0
        and cfg["loss"]["pu_weight"] > 0
    ):
        raise ValueError("Invalid B3 training policy")
    configure(cfg["seed"])
    if windows is None:
        windows = list(cohort.windows("validation", cfg["valid_side"]))
    if not windows or any(
        b["window"]["split"] != "validation"
        or b["window"]["patch"] != cfg["valid_side"]
        for b in windows
    ):
        raise ValueError("B3 requires fixed S1A validation windows")
    policy = protocol(cohort, cfg, windows)
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "protocol.json"
    if marker.exists():
        if json.loads(marker.read_text()) != policy:
            raise ValueError("B3 protocol mismatch. Use a separate run.")
    elif any(root.iterdir()):
        raise ValueError("Missing B3 protocol in nonempty run")
    else:
        v2.atomic_json(marker, policy)
    directory = root / "checkpoints"
    directory.mkdir(exist_ok=True)
    cuda = device.startswith("cuda")
    model, state, last, best = v2._recover(root, policy, device)
    model.check_side(cfg["side"])
    model.check_side(cfg["valid_side"])
    v2._publish(root, last, best)
    first = last["step"] if last else 0
    print(
        f"B3 BF16 · {sum(p.numel() for p in model.parameters()):,} parámetros · "
        f"{cfg['side']}³ · batch {cfg['batch']} · inicio {first} · límite {end}",
        flush=True,
    )
    if first >= end:
        return last, best
    opt = v2._optimizer(model, cfg, cuda)
    elapsed, ranked = 0.0, []
    if state is not None:
        elapsed = state["seconds"]
        ranked = list(state["earlier_validations"])
        if last["score"] is not None:
            ranked.append(last)
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if cuda:
            if state["cuda_rng"] is None:
                raise ValueError("Missing CUDA RNG")
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        del state
    model.train()
    loader = _loader(cohort, cfg, first, end, cuda)
    start, t0, totals, intervals = first, time.perf_counter(), {}, []
    for step, cpu in enumerate(loader, first + 1):
        stats = _step(model, opt, cfg, transfer(cpu, device), step)
        for name, value in stats.items():
            totals[name] = totals.get(name, 0.0) + value.detach()
        valid = step % cfg["valid_every"] == 0 or step == cfg["steps"]
        snapshot = valid or step % cfg["save_every"] == 0 or step == end
        if step % cfg["log_every"] and not snapshot:
            continue
        if cuda:
            torch.cuda.synchronize(device)
        duration = time.perf_counter() - t0
        elapsed += duration
        count = step - start
        row = {k: v.item() / count for k, v in totals.items()}
        row.update(
            step=step,
            updates=count,
            ms_per_step=1000 * duration / count,
            lr=opt.param_groups[0]["lr"],
        )
        if cuda:
            row["peak_reserved_gib"] = torch.cuda.max_memory_reserved(device) / 2**30
        if not all(math.isfinite(v) for v in row.values()):
            raise FloatingPointError("Nonfinite training statistics")
        _report(row, end)
        intervals.append(row)
        totals, start = {}, step
        if snapshot:
            report = evaluate(model, windows) if valid else None
            if report:
                print(
                    f"S1A · ventanas · familia exacta Top 10% {report['score']:.2%} · "
                    f"volumen P≥0,5 {report['predicted_share']:.2%}",
                    flush=True,
                )
            last, best = v2._snapshot(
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
                    "next_patch": step * cfg["batch"],
                    "seconds": elapsed,
                    "parent": last["sha256"] if last else None,
                    "teacher": None,
                    "layers": {},
                    "loss": cfg["loss"],
                    "mix": 0.0,
                    "validation": report,
                    "previous_best": best,
                    "earlier_validations": ranked,
                    "training_intervals": intervals,
                },
            )
            v2.atomic_json(
                directory / Path(last["file"]).with_suffix(".json"),
                {**last, "training_intervals": intervals, "validation": report},
            )
            print("Respaldo verificado", last["file"], flush=True)
            if valid:
                ranked.append(last)
            intervals = []
        t0 = time.perf_counter()
    if last is None or last["step"] != end:
        raise RuntimeError("Incomplete data stream")
    return last, best
