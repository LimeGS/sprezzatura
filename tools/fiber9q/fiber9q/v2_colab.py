"""Run a separate BF16 V2 experiment with local data and durable checkpoints."""

import argparse
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import torch

from . import v2
from .bench import fidelity, simulate
from .data import Cohort
from .export import bundle, load, native, sha
from .model import TINY
from .v2_eval import evaluate


def worker(folder):
    """Compile the standalone CPU parity worker from the pinned source tree."""
    exe = folder / "sprezzatura-nn-fiber9"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-ffp-contract=off",
            "-pthread",
            "-ffunction-sections",
            "-fdata-sections",
            "-Wl,--gc-sections",
            "-Iengine/include",
            "-Iengine/src/nn",
            "engine/src/nn/cpu.cpp",
            "engine/src/nn/profile.cpp",
            "engine/src/nn/fiber9.cpp",
            "engine/src/workflow/json.cpp",
            "-lcrypto",
            "-o",
            str(exe),
        ],
        cwd=Path(__file__).resolve().parents[3],
        check=True,
    )
    subprocess.run([str(exe), "selftest"], check=True)
    return exe


def data(base):
    for folder in (
        "fiber9q_data/dataset004",
        "fibra9_r2/dataset004-r2",
        "fiber9q_v2_data/dataset004",
    ):
        manifest = base / folder / "manifest.json"
        if manifest.exists():
            print("Dataset004", manifest, flush=True)
            return Cohort(manifest)
    print(
        "Preparing Dataset004 at 9 µm under https://dl.ash2txt.org/LICENSE.txt",
        flush=True,
    )
    return Cohort.prepare(
        base / "fibra9_r2/cache", base / "fiber9q_v2_data/dataset004", jobs=1
    )


def _parity(model, worker_path, export, pin, batch):
    actual, _, _ = native(
        worker_path, export, pin, [batch], device="cpu", warmup=0, repeat=1
    )
    return fidelity(simulate(model, {}, [batch]), actual)


def preflight(cohort, worker_path, tmp):
    """Use V2 for two physical batches, including a checkpoint boundary."""
    cfg = v2.config()
    cfg.update(
        model=TINY,
        side=24,
        valid_side=24,
        steps=2,
        workers=0,
        log_every=1,
        save_every=1,
        valid_every=2,
    )
    rows = list(cohort.windows("validation", 24, count=2))
    root = tmp / "probe"
    first, _ = v2.fit(cohort, cfg, root, "cpu", until=1, windows=rows)
    last, _ = v2.fit(cohort, cfg, root, "cpu", windows=rows)
    policy = json.loads((root / "protocol.json").read_text())
    model, state = v2.restore(root, last, policy)
    initial, _ = v2.restore(root, first, policy)
    if (
        state["parent"] != first["sha256"]
        or state["next_patch"] != 4
        or not state["optimizer"]["state"]
        or torch.equal(initial.head.weight, model.head.weight)
    ):
        raise RuntimeError("V2 optimizer or resume check failed")
    model.eval()
    export = bundle(tmp / "probe-export", model, last["sha256"], {}, 24)
    check = _parity(model, worker_path, export, last["sha256"], rows[0])
    if not check["passed"]:
        raise RuntimeError(f"CPU preflight parity failed {check}")
    print("V2 preflight passed", check["worst"], flush=True)


def _export(root, model, pin, windows, worker_path, side):
    """Write immutable exports. Recheck complete bundles on subsequent invocations."""
    folder = root / "exports" / pin / f"side-{side}"
    record = folder / "binding.json"
    if record.is_file():
        info = json.loads(record.read_text())
        path = folder / info["file"]
        if (
            path.resolve().parent.parent != folder.resolve()
            or sha(path) != info["sha256"]
        ):
            raise ValueError("invalid export receipt")
        meta = json.loads(path.read_text())
        if (
            meta["checkpoint_sha256"] != pin
            or meta["side"] != side
            or meta["weights_sha256"] != sha(path.parent / "weights.bin")
        ):
            raise ValueError("invalid exported weights")
        return info
    path, digest = bundle(folder / str(time.time_ns()), model, pin, {}, side)
    meta = json.loads(path.read_text())
    if sha(path) != digest or meta["weights_sha256"] != sha(
        path.parent / "weights.bin"
    ):
        raise ValueError("export readback failed")
    check = _parity(model, worker_path, (path, digest), pin, windows[0])
    info = {
        "file": str(path.relative_to(folder)),
        "sha256": digest,
        "path": str(path.relative_to(root)),
        "checkpoint_sha256": pin,
        "cpu_parity_one_window": check,
    }
    v2.atomic_json(record, info)
    return info


def _comparison(cohort, reference, windows, device):
    path, digest = reference
    model, state = load(path, digest, device)
    if (
        state["cohort"] != cohort.fingerprint
        or state["layers"]
        or state["step"] != 10000
        or state["training"]["side"] != 64
        or state.get("teacher") is not None
    ):
        raise ValueError("incompatible reference checkpoint")
    return {"sha256": digest, **evaluate(model, windows)}


def finish(cohort, root, windows, last, best, worker_path, device, reference=None):
    policy = json.loads((root / "protocol.json").read_text())
    model, selected = v2.restore(root, best, policy)
    model.eval()
    final = selected if last == best else v2.restore(root, last, policy)[1]
    cfg = policy["training"]
    result = {
        "best": best,
        "last": last,
        "validation": selected["validation"],
        "final_validation": final["validation"],
        "cohort": cohort.fingerprint,
        "train_seconds": final["seconds"],
        "test_opened": False,
        "exports": {},
    }
    print("Best V2", best, flush=True)
    print("S1A best", selected["validation"]["macro"], flush=True)
    for side in sorted({cfg["side"], cfg["valid_side"]}):
        rows = (
            windows
            if side == cfg["valid_side"]
            else list(cohort.windows("validation", side, count=1))
        )
        print(
            f"Checking BF16 export on one {side}³ window with the CPU worker",
            flush=True,
        )
        info = _export(root, model, best["sha256"], rows, worker_path, side)
        result["exports"][str(side)] = info
        print(
            "Export",
            root / info["path"],
            info["sha256"],
            info["cpu_parity_one_window"],
            flush=True,
        )
    v2.atomic_json(root / "results.json", result)
    # Always retain the full V2 report and exports even when the V1 file
    # has moved or no longer matches its independent user-supplied pin.
    if cfg["side"] > cfg["valid_side"]:
        result["larger_context"] = evaluate(
            model.to(device), windows, context=(cohort, cfg["side"])
        )
        print(
            "S1A best with extra context on the same targets",
            result["larger_context"]["macro"],
            flush=True,
        )
        v2.atomic_json(root / "results.json", result)
    if reference:
        try:
            result["v1"] = _comparison(cohort, reference, windows, device)
        except (OSError, ValueError, KeyError) as exc:
            result["reference_error"] = str(exc)
            print("V1 comparison unavailable", exc, flush=True)
        else:
            print("S1A V1", result["v1"]["macro"], flush=True)
            print(
                "V1 / V2 last / V2 best",
                result["v1"]["score"],
                last["score"],
                best["score"],
                flush=True,
            )
        v2.atomic_json(root / "results.json", result)
    if not all(
        r["cpu_parity_one_window"]["passed"] for r in result["exports"].values()
    ):
        raise RuntimeError(
            "Export parity failed. See results.json. Checkpoints are intact."
        )
    return result


def run(base, root, until, device, rate, reference=None, *, smoke=False):
    t0 = time.perf_counter()
    if device.startswith("cuda"):
        if not (
            torch.cuda.is_available()
            and torch.cuda.is_bf16_supported(including_emulation=False)
        ):
            raise RuntimeError("Select a CUDA device with native BF16")
        print(
            torch.cuda.get_device_name(0),
            torch.__version__,
            torch.version.cuda,
            flush=True,
        )
    cfg = v2.config()
    if smoke:
        cfg.update(
            model=TINY,
            side=24,
            valid_side=16,
            steps=4,
            workers=0,
            valid_every=2,
            save_every=1,
            log_every=1,
        )
    if not 1 <= until <= cfg["steps"] or not math.isfinite(rate) or rate < 0:
        raise ValueError("invalid pause or compute unit rate")
    cohort = data(base)
    print("Dataset", cohort.fingerprint, cohort.describe()["counts"], flush=True)
    print("V2", root, "S3 reserved", flush=True)
    with tempfile.TemporaryDirectory(prefix="f9-v2-", dir=base) as tmp:
        worker_path = worker(Path(tmp))
        print(
            "Independent two-step CPU probe. Its weights and reports are temporary.",
            flush=True,
        )
        preflight(cohort, worker_path, Path(tmp))
        print(
            "Main run",
            device,
            "model",
            cfg["model"],
            "validation side",
            cfg["valid_side"],
            flush=True,
        )
        rows = list(
            cohort.windows("validation", cfg["valid_side"], count=4 if smoke else None)
        )
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        last, best = v2.fit(cohort, cfg, root, device, until=until, windows=rows)
        if last["step"] == cfg["steps"]:
            finish(cohort, root, rows, last, best, worker_path, device, reference)
        if device.startswith("cuda"):
            print(
                "Peak reserved GiB", round(torch.cuda.max_memory_reserved() / 2**30, 2)
            )
    elapsed = time.perf_counter() - t0
    print(f"Invocation {elapsed / 60:.2f} min", flush=True)
    if rate:
        print(
            f"Estimated compute units for this invocation {rate * elapsed / 3600:.2f}"
        )
    print("Latest", last, "Best", best, "Output", root, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("/content"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--until", type=int, default=10000)
    p.add_argument("--uc-hour", type=float, default=0.0)
    p.add_argument("--reference", nargs=2, metavar=("PT", "SHA256"))
    args = p.parse_args()
    run(
        args.base.resolve(),
        args.out.resolve(),
        args.until,
        "cuda:0",
        args.uc_hour,
        args.reference,
    )


if __name__ == "__main__":
    main()
