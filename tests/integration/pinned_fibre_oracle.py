"""SDK-072: compare synthetic CPU FP32 windows with the archived adapter.

The pinned source tree is read only during this isolated test. No archived
weights, CLI installation or network service is needed.
"""

import hashlib
import json
import socket
import struct
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
TREE = "687bfcb71b727a7bbeebcb068a753fac7977725f"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference(root, windows):
    # d8d9c6e:components/cli/src/winding_field. Load only test dependencies.
    package = root / "archived_reference"
    (package / "_vendor").mkdir(parents=True)
    for file in (
        "models.py",
        "util.py",
        "_vendor/qual_model.py",
        "_vendor/qual_plans.json",
    ):
        (package / file).write_bytes(
            subprocess.check_output(
                ["git", "--no-replace-objects", "show", TREE + ":" + file], cwd=ROOT
            )
        )
    sys.path.insert(0, str(root))
    try:
        from archived_reference import models
        from archived_reference._vendor import qual_model
    finally:
        sys.path.pop(0)
    plans = json.loads((package / "_vendor/qual_plans.json").read_bytes())
    cfg = plans["configurations"]["3d_fullres"]["architecture"]["arch_kwargs"]
    cfg["features_per_stage"] = [2] * cfg["n_stages"]
    cfg["n_blocks_per_stage"] = [1] * cfg["n_stages"]
    detector = qual_model.FiberDetector
    net = detector(plans)
    weights = net.backbone.state_dict()
    auxiliary = {
        k: v for k, v in net.state_dict().items() if not k.startswith("backbone.")
    }
    saved = root / "reference.pt"
    torch.save({"network_weights": weights, "auxiliary_weights": auxiliary}, saved)
    torch.save({"fibre_unet": weights}, root / "native.pt")
    expected = []
    with (
        patch.object(qual_model, "FiberDetector", lambda _: detector(plans)),
        patch.object(models, "QUAL_MODEL_SHA", sha(saved)),
    ):
        adapter = models.QualV2(path=saved, device="cpu", offline=True)
        for window in windows:
            full = torch.from_numpy(
                adapter.predict(window)[2][16:112, 16:112, 16:112]
            ).permute(3, 0, 1, 2)
            pooled = torch.nn.functional.avg_pool3d(full, 2)
            expected.append(
                [(x * 255).round().numpy().astype(np.int16) for x in (full, pooled)]
            )
    return expected


def compare(worker, root):
    if version("dynamic-network-architectures") != "0.4.4":
        raise ValueError(
            "install the pinned test dependency from tools/ci/locks/cli-cpu.txt"
        )
    torch.manual_seed(23)
    torch.set_num_threads(1)
    windows = np.random.default_rng(23).integers(
        256, size=(3, 128, 128, 128), dtype=np.uint8
    )
    windows[1] //= 4
    windows[2, :64] = 0
    expected = reference(root, windows)
    weights = root / "native.pt"
    stage = root / "stage"
    stage.mkdir()
    host, child = socket.socketpair()
    host.settimeout(180)
    deltas = []
    with (
        host,
        child,
        subprocess.Popen(
            [
                worker,
                "fibre-unet",
                "cpu",
                weights,
                stage,
                "--stream",
                "128",
                "16",
                "2",
                "fp32",
                "eager",
                "both",
            ],
            env={
                "PATH": "/nonexistent",
                "SPREZZATURA_NN_CHECKPOINT_SHA256": sha(weights),
            },
            stdin=child,
            stdout=subprocess.DEVNULL,
        ) as proc,
    ):
        child.close()
        try:
            with host.makefile("rb") as stream:
                if stream.read(1) != b"R":
                    raise RuntimeError("worker startup")
                for start, count in ((0, 2), (2, 1)):
                    host.sendall(
                        b"B"
                        + struct.pack("<I", count)
                        + windows[start : start + count].tobytes()
                    )
                    if stream.read(1) != b"Y":
                        raise RuntimeError("batch reply")
                    for pair in expected[start : start + count]:
                        values = []
                        for want in pair:
                            actual = np.frombuffer(
                                stream.read(want.size), dtype=np.uint8
                            ).reshape(want.shape)
                            values.append(
                                np.abs(actual - want).max(axis=(1, 2, 3)).tolist()
                            )
                        deltas.append(values)
            host.shutdown(socket.SHUT_WR)
            if proc.wait(timeout=30):
                raise RuntimeError("worker exit")
        finally:
            if proc.poll() is None:
                proc.kill()
    print(
        json.dumps(
            {
                "adapter_tree": TREE,
                "worker_sha256": sha(worker),
                "checkpoint_sha256": sha(weights),
                "torch": torch.__version__,
                "numpy": np.__version__,
                "max_delta_by_window_scale_family": deltas,
            }
        )
    )
    if np.max(deltas) > 1:
        raise AssertionError("SDK-072 exceeded one uint8 level")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        compare(Path(sys.argv[1]).resolve(strict=True), Path(folder))
