"""Two isolated phases for the B3 BF16 experiment on a Colab GPU."""

import argparse
import json
import math
import tempfile
import time
from pathlib import Path

import torch

from .. import v2, v2_colab
from ..data import Cohort
from ..export import bundle, sha
from .train import config, fit, protocol


def preflight(cohort: Cohort, worker: Path, tmp: Path) -> None:
    """Exercise the B3 graph, AdamW state, restart and C++ transport on short crops."""
    cfg = config()
    cfg.update(
        side=24,
        valid_side=24,
        steps=2,
        workers=0,
        log_every=1,
        save_every=1,
        valid_every=2,
    )
    views = list(cohort.windows("validation", 24, count=2))
    run = tmp / "probe"
    first, _ = fit(cohort, cfg, run, "cpu", until=1, windows=views)
    last, _ = fit(cohort, cfg, run, "cpu", windows=views)
    expected = protocol(cohort, cfg, views)
    initial, _ = v2.restore(run, first, expected)
    model, state = v2.restore(run, last, expected)
    if (
        state["parent"] != first["sha256"]
        or state["next_patch"] != 4
        or not state["optimizer"]["state"]
        or torch.equal(initial.head.weight, model.head.weight)
        or torch.equal(
            initial.affines["enc0_1_spatial"].weight,
            model.affines["enc0_1_spatial"].weight,
        )
    ):
        raise RuntimeError("B3 optimizer or restart check failed")
    digest = last["sha256"]
    exported = bundle(tmp / "export", model.eval(), digest, {}, 24)
    check = v2_colab._parity(model, worker, exported, digest, views[0])
    if not check["passed"]:
        raise RuntimeError(f"B3 preflight failed {check}")
    print("Prueba B3 y paridad C++ en CPU correctas", check["worst"], flush=True)


def train(cohort: Cohort, root: Path, base: Path, until: int, device: str) -> dict:
    cfg = config()
    if not 1 <= until <= cfg["steps"]:
        raise ValueError("El límite debe estar entre 1 y 10000")
    reviewed = sum("background" in row for row in cohort.splits["train"])
    print(
        f"S5 · {reviewed} de 9 cubos con fondo revisado. "
        "Las zonas sin etiquetar se tratan como desconocidas."
    )
    print("Prueba temporal · dos pasos con recarga y exportación · CPU", flush=True)
    with tempfile.TemporaryDirectory(dir=base) as temp:
        tmp = Path(temp)
        preflight(cohort, v2_colab.worker(tmp), tmp)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    print(
        "Entrenamiento B3 · S5 · sin teacher ni pseudoetiquetas · S3 reservado",
        flush=True,
    )
    last, best = fit(cohort, cfg, root, device, until=until)
    if device.startswith("cuda"):
        print(
            f"VRAM máxima de entrenamiento · asignada {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
            f" · reservada {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB"
        )
    print("Último paso", last["step"], "· mejor en ventanas", best and best["step"])
    return last


def candidates(state: dict, last: dict) -> list[dict]:
    """Take a regular grid and the highest window recall, with no duplicate steps."""
    cfg = state["training"]
    history = [*state["earlier_validations"], last]
    if (
        cfg["experiment"] != "fiber9q-b3-bf16"
        or state["step"] != last["step"]
        or last["step"] != cfg["steps"]
        or [r["step"] for r in history]
        != [*range(cfg["valid_every"], cfg["steps"], cfg["valid_every"]), cfg["steps"]]
        or any(r["score"] is None or not math.isfinite(r["score"]) for r in history)
    ):
        raise ValueError("Incomplete B3 validation history")
    best = max(history, key=lambda r: r["score"])
    return [
        r
        for r in history
        if r == best or r == last or r["step"] % cfg["trace_every"] == 0
    ]


def publish(root: Path, model, chosen: dict, pin: str) -> dict:
    """Only publish a 264³ graph identical to the one executed during selection."""
    from .select import export_264

    target = root / "exports" / chosen["sha256"] / "side-264"
    receipt = target / "binding.json"
    if receipt.is_file():
        info = json.loads(receipt.read_text())
        path = target / info["file"]
        if path.resolve().parent.parent != target.resolve():
            raise ValueError("Invalid B3 export path")
    else:
        path, _ = export_264(target / str(time.time_ns()), model, chosen["sha256"])
    if sha(path) != pin:
        raise ValueError("B3 export differs from the traced manifest")
    meta = json.loads(path.read_text())
    if (
        meta["checkpoint_sha256"] != chosen["sha256"]
        or meta["side"] != 264
        or sha(path.with_name("weights.bin")) != meta["weights_sha256"]
    ):
        raise ValueError("B3 export failed readback")
    info = {
        "file": str(path.relative_to(target)),
        "path": str(path.relative_to(root)),
        "sha256": pin,
        "checkpoint_sha256": chosen["sha256"],
        "weights_sha256": meta["weights_sha256"],
    }
    v2.atomic_json(receipt, info)
    return info


def finish(cohort: Cohort, root: Path, base: Path, device: str) -> dict:
    from .select import select

    cfg = config()
    policy = protocol(cohort, cfg, cohort.windows("validation", cfg["valid_side"]))
    last = json.loads((root / "last.json").read_text())
    _, state = v2.restore(root, last, policy)
    entries = candidates(state, last)
    seconds = state["seconds"]
    del state
    report = select(cohort, root, base, entries, device=device)
    best = report["best"]
    model, state = v2.restore(root, best, policy)
    pin = report["ranking"][0]["manifest_sha256"]
    export = publish(root, model.eval(), best, pin)
    result = {
        "best": best,
        "last": last,
        "selection": report,
        "export_264": export,
        "cohort": cohort.fingerprint,
        "train_seconds": seconds,
        "test_evaluated": False,
        "window_validation": state["validation"],
    }
    v2.atomic_json(root / "results.json", result)
    v2.atomic_json(root / "selected.json", best)
    print("Checkpoint elegido", root / "checkpoints" / best["file"])
    print("Exportación nativa BF16", root / export["path"])
    print("SHA-256 del manifiesto", export["sha256"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("train", "select"))
    p.add_argument("--base", type=Path, default=Path("/content"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--until", type=int, default=10000)
    args = p.parse_args()
    if not (
        torch.cuda.is_available()
        and torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise RuntimeError("Seleccioná una GPU con BF16 nativo en Colab.")
    print(
        torch.cuda.get_device_name(0),
        f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB",
        "· PyTorch",
        torch.__version__,
        "· CUDA",
        torch.version.cuda,
    )
    root, base = args.out.resolve(), args.base.resolve()
    cohort = v2_colab.data(base)
    print(
        "Dataset004 · 9 µm", cohort.fingerprint, cohort.describe()["counts"], flush=True
    )
    if args.phase == "train":
        train(cohort, root, base, args.until, "cuda:0")
    else:
        finish(cohort, root, base, "cuda")


if __name__ == "__main__":
    main()
