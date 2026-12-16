"""Bind native-only trace contexts to one verified BF16 V2 weight bundle."""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from fiber9q.data import Cohort
from fiber9q.export import sha
from fiber9q.model import DEFAULT, graph
from fiber9q.v2 import atomic_json

from . import trace_ckpts

SIDES = (192, 224, 256, 264, 288, 320, 384)


@lru_cache(maxsize=4)
def _source(
    candidate: trace_ckpts.Candidate, cohort: Cohort, base: Path
) -> tuple[Path, str]:
    # Retain the pin returned by the verified export, never one read from disk.
    return trace_ckpts.export_candidate(candidate, cohort, base / "source192", 192)


def _check_side(side: int) -> None:
    if type(side) is not int or side not in SIDES:
        raise ValueError("Unsupported trace ablation side")
    widths, depths = DEFAULT["widths"], DEFAULT["depths"]
    for level, (width, depth) in enumerate(zip(widths, depths, strict=True)):
        channels = width * (DEFAULT["expansion"] if depth else 1)
        if side == 384 and level == 0:
            # The verified graph routes its 64-channel full-resolution tensors
            # only through pointwise GEMMs and size_t normalization. The native
            # backend independently rejects a cuDNN fallback with large strides.
            if widths != [32, 64, 128, 192] or DEFAULT["expansion"] != 2:
                raise ValueError("384 requires the V2 reference architecture")
            if os.getenv("SPREZZATURA_NN_POINTWISE") == "cudnn":
                raise ValueError("384 requires pointwise GEMM")
            channels = width
        if channels * (side >> level) ** 3 > 2**31 - 1:
            raise ValueError("Tensor stride exceeds cuDNN limit")


def export_ablation(
    candidate: trace_ckpts.Candidate, cohort: Cohort, base: Path, side: int
) -> tuple[Path, str]:
    """Use a fresh temporary base for each candidate and launch."""
    _check_side(side)
    if candidate.label != "V2-006000" or candidate.step != 6000:
        raise ValueError("Expected the V2-006000 ablation checkpoint")
    source, pin = _source(candidate, cohort, base)
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("Source manifest SHA256 mismatch")
    manifest = json.loads(raw)
    if manifest != {
        "schema": "fiber9q-v1",
        "model": "fiber9q",
        "side": 192,
        "batch": 1,
        "voxel_size_um": 9,
        "checkpoint_sha256": candidate.sha256,
        "weights_sha256": sha(source.with_name("weights.bin")),
        "ops": graph(**DEFAULT),
        "config": DEFAULT,
        "profile": {},
    }:
        raise ValueError("Unexpected BF16 V2 manifest, graph or weights SHA256")
    target = source.with_name(f"manifest-{side}.json")
    atomic_json(target, {**manifest, "side": side})
    return target, sha(target)
