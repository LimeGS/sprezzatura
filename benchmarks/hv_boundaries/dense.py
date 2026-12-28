"""Generate unpooled Qual V2 probabilities from the pinned PHerc1447 replay."""

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from replay import CROPS, hold, pilot

REV = "2a8a26a70754a5d90aeca91f9ef8e7130e6e4f81"
FILES = {
    "checkpoint_final.pth": "b8519a4ce4044c93ed98af0c278628fdcdfdd8808275b3c8becd7211f38b7967",
    "model.py": "26b9781e6eb6f20b65f272a491f1856e300b9066ef673f2cecdbb247ce6b3323",
    "plans.json": "a81fd986d0812688de753a72360706897b0bd29e55fd1d6d0cb29f7e31063f65",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(folder):
    for name, pin in FILES.items():
        if digest(folder / name) != pin:
            raise ValueError(f"Incorrect Qual V2 file {name}")
    spec = importlib.util.spec_from_file_location("pinned_afv_v2", folder / "model.py")
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    net = model.load_model(folder, device="cpu").to(
        memory_format=torch.channels_last_3d
    )
    return net.eval(), model.normalize_ct


@torch.inference_mode()
def infer(net, normalize, ct):
    x = torch.from_numpy(ct)[None, None].float()
    logits = net(normalize(x).contiguous(memory_format=torch.channels_last_3d))["seg"]
    if tuple(logits.shape) != (1, 4, 128, 128, 128):
        raise ValueError("Wrong logit geometry")
    # Same four-class normalization and V,H order as wf::nn::op::FibreSoftmax.
    probs = logits.float().softmax(1)[0, 1:3].permute(1, 2, 3, 0).contiguous().numpy()
    if not np.isfinite(probs).all() or np.any(probs.sum(-1) > 1.00001):
        raise ValueError("Invalid dense scores")
    return probs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "binary", "source", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    net, normalize = load(args.model)
    args.dest.mkdir(parents=True)
    for crop in hold + pilot:
        t = time.monotonic()
        source = args.source / str(crop)
        target = args.dest / str(crop)
        target.mkdir()
        for name in ("ct.npy", "rays.npy", "fibres.bin"):
            shutil.copyfile(source / name, target / name)
        ct = np.load(target / "ct.npy", allow_pickle=False)
        if (
            ct.shape != (128, 128, 128)
            or ct.dtype != np.uint8
            or hashlib.sha256(ct.tobytes()).hexdigest() != CROPS[str(crop)]["ct_sha256"]
        ):
            raise ValueError("CT identity mismatch")
        sparse = subprocess.check_output([args.binary, target, "80", "normal"])
        if sparse != (source / "80-normal.csv").read_bytes():
            raise ValueError("Sparse baseline drift")
        (target / "sparse.csv").write_bytes(sparse)
        probs = infer(net, normalize, ct)
        np.save(target / "qual.npy", probs)
        np.save(target / "validity.npy", np.ones(ct.shape, dtype=bool))
        for mode in ("normal", "swap", "reverse", "both"):
            with (target / f"{mode}.csv").open("xb") as out:
                subprocess.run(
                    [args.binary, target, "80", mode], stdout=out, check=True
                )
        receipt = {
            "crop": crop,
            "model": REV,
            "torch": str(torch.__version__),
            "seconds": time.monotonic() - t,
            "sha256": {f.name: digest(f) for f in sorted(target.iterdir())},
        }
        (target / "receipt.json").write_text(json.dumps(receipt, indent=2))
        print(
            crop, round(receipt["seconds"], 2), probs.mean(axis=(0, 1, 2)), flush=True
        )


if __name__ == "__main__":
    main()
