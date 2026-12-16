"""Pin a new training checkpoint and emit the stand-alone Fiber9Q graph."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .model import Fiber9Q, bf
from .quant import pack_weight


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n"
    )


def save(path, state):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        torch.save({"schema": "fiber9q-train-v1", **state}, f)
    Path(f.name).replace(path)
    digest = sha(path)
    path.with_suffix(".sha256").write_text(f"{digest}  {path.name}\n")
    return digest


def load(path, digest, device="cpu"):
    # Verify the same stream that weights_only will deserialize.
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("checkpoint SHA256 mismatch")
        f.seek(0)
        state = torch.load(f, map_location="cpu", weights_only=True)
    if state["schema"] != "fiber9q-train-v1":
        raise ValueError("unexpected checkpoint schema")
    with torch.random.fork_rng(devices=[]):
        model = Fiber9Q(state["config"])
    if any(
        t.dtype != torch.float32 or not torch.isfinite(t).all()
        for t in state["model"].values()
    ):
        raise ValueError("invalid master weights")
    model.load_state_dict(state["model"], strict=True)
    model.program(state["layers"])
    return model.to(device), state


@torch.no_grad()
def bundle(folder, model, digest, layers, side):
    """Private builder. Caller verifies the source digest before loading weights."""
    if not 8 <= side <= 192 or side % (2 ** (len(model.config["widths"]) - 1)):
        raise ValueError("invalid side")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    ops = model.program(layers)
    with (folder / "weights.bin").open("xb") as out:

        def put(t):
            a = t.detach().cpu().contiguous().numpy()
            if a.dtype not in (np.float32, np.uint8) or not np.isfinite(a).all():
                raise ValueError("invalid export tensor")
            out.write(a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes())

        for o in ops:
            name = o["id"]
            spec = layers.get(name, {})
            if o["op"] == "conv":
                w = model.affines[name].weight
                if o["precision"] == "bf16":
                    put(bf(w))
                else:
                    o["activation_clip"] = spec.get("activation_clip", 1.0)
                    values = pack_weight(w, spec)
                    for k in ("codes", "factor", "smooth", "sf"):
                        if k in values:
                            put(values[k])
            elif o["op"] == "norm":
                put(model.norms[name].weight)
                put(model.norms[name].bias)
            elif o["op"] == "head":
                for t in (model.head.weight, model.head.bias):
                    put(t if o["precision"] == "fp32" else bf(t))
    path = folder / "manifest.json"
    write_json(
        path,
        {
            "schema": "fiber9q-v1",
            "model": "fiber9q",
            "side": side,
            "batch": 1,
            "voxel_size_um": 9,
            "checkpoint_sha256": digest,
            "weights_sha256": sha(folder / "weights.bin"),
            "ops": ops,
            "config": model.config,
            "profile": layers,
        },
    )
    return path, sha(path)


def export(folder, path, digest, side, layers=None):
    model, state = load(path, digest)
    return bundle(
        folder, model, digest, state["layers"] if layers is None else layers, side
    )


def native(
    worker, binding, digest, batches, *, device="cpu", warmup=1, repeat=3, profile=False
):
    """Run a persistent worker for all windows, bounding pipe RAM with files."""
    path, pin = binding
    if sha(path) != pin:
        raise ValueError("manifest SHA256 mismatch")
    info = json.loads(path.read_text())
    if info["checkpoint_sha256"] != digest:
        raise ValueError("source checkpoint mismatch")
    side = info["side"]
    q = sum(o["precision"] in ("fp8", "nvfp4") for o in info["ops"])
    cmd = [
        str(worker),
        str(path),
        pin,
        device,
        str(warmup),
        str(repeat),
        str(int(profile)),
        digest,
    ]
    with tempfile.TemporaryFile() as src, tempfile.TemporaryFile() as dst:
        for b in batches:
            x = b["ct"].numpy()
            if x.shape != (1, 1, side, side, side) or not np.isfinite(x).all():
                raise ValueError("invalid CT")
            src.write(x.astype("<f4", copy=False).tobytes())
        src.seek(0)
        started = time.perf_counter()
        result = subprocess.run(
            cmd,
            stdin=src,
            stdout=dst,
            stderr=subprocess.PIPE,
            check=False,
            env={**os.environ, "SPREZZATURA_NN_PROFILE": "0"},
        )
        wall = time.perf_counter() - started
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace")[-2000:])
        try:
            logs = [json.loads(line) for line in result.stderr.splitlines()]
        except json.JSONDecodeError as e:
            raise RuntimeError(
                f"unexpected worker diagnostics {result.stderr[-1200:]!r}"
            ) from e
        if (
            not logs
            or len(logs) != len(batches)
            or dst.tell() != 64 * side**3 * len(logs)
        ):
            raise ValueError("invalid native reply size")
        for r in logs:
            if (
                r["accelerated"] != (q if device.startswith("cuda") else 0)
                or r["quantized"] != q
                or r["checkpoint_sha256"] != digest
                or r["manifest_sha256"] != pin
                or len(r["latency_ms"]) != repeat
                or not all(0 < t < float("inf") for t in r["latency_ms"])
            ):
                raise ValueError("unexpected kernel dispatch or timing")
        dst.seek(0)
        out = np.fromfile(dst, dtype="<f4").reshape(len(logs), 1, 16, side, side, side)
        if not np.isfinite(out).all():
            raise ValueError("nonfinite native prediction")
    return out, logs, wall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("out", type=Path)
    parser.add_argument("--side", type=int, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--bf16", action="store_true")
    mode.add_argument("--profile", type=Path)
    a = parser.parse_args()
    profile = json.loads(a.profile.read_text()) if a.profile else {} if a.bf16 else None
    path, pin = export(a.out, a.checkpoint, a.sha256, a.side, profile)
    print(pin, path)


if __name__ == "__main__":
    main()
