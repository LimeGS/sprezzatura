"""Train one model on CPU or CUDA. CUDA training does not need a packed GPU."""

import argparse
import json
from pathlib import Path

import torch

from .bench import Bench
from .data import Cohort
from .export import load, write_json
from .study import preflight
from .train import Artifact, fit


def pinned(pair):
    if pair is None:
        return None
    path, digest = pair
    _, state = load(path, digest)
    return Artifact(Path(path), digest, state["seconds"], state["step"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--bin", type=Path, default=Path("build/cpp"))
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--until", type=int)
    parser.add_argument("--teacher", nargs=2, metavar=("PT", "SHA256"))
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--profile", type=Path, help="matched layer policy for fresh QAT"
    )
    action.add_argument("--resume", nargs=2, metavar=("PT", "SHA256"))
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    teacher = pinned(args.teacher)
    parent = pinned(args.resume)
    layers = json.loads(args.profile.read_text()) if args.profile else None
    if args.device != "cpu" and not torch.cuda.is_bf16_supported():
        raise ValueError("the device lacks BF16")
    cohort = Cohort(args.manifest)
    args.out.mkdir(parents=True, exist_ok=False)
    # This tests the native CPU reference on any host. The study verifies CUDA dispatch.
    preflight(cohort, args.out / "preflight", Bench(args.bin, "cpu", cfg))
    tail = fit(
        cohort,
        cfg,
        args.out / "train",
        args.device,
        layers=layers,
        parent=parent,
        until=args.until,
        teacher=teacher,
        loss={"distill_weight": cfg["distill_weight"]} if teacher else None,
    )
    result = [
        {"name": a.path.name, "step": a.step, "pin": a.pin, "seconds": a.seconds}
        for a in tail.values()
    ]
    write_json(args.out / "checkpoints.json", result)
    print(result[-1])


if __name__ == "__main__":
    main()
