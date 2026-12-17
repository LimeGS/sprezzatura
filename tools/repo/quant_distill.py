"""Distill a bounded low-rank Winding residual on calibration maps only.

The teacher and student remain frozen. Straight-through updates optimize
the adapter factors with signed eight-bit rounding in each forward pass.
Only the two corrected output channels make a host round trip in CUDA.
"""

import hashlib
import json

import numpy as np


def _features(logit, phase, distance, side):
    angle = (2 * np.pi) * phase
    return np.column_stack(
        (
            np.ones_like(logit),
            np.tanh(logit / 3),
            np.sin(angle),
            np.cos(angle),
            np.maximum(0, 1 - 8 * distance / side),
        )
    )


def _quantize(x):
    scale = np.maximum(np.max(np.abs(x), axis=0), 1.0e-12) / 127
    return np.rint(x / scale).astype(np.int8), scale


def fit(model, teacher, student, *, profile, rank=1, steps=16):
    """Fit from paired NCZYX maps. Return a JSON value for output_adapter."""
    side = profile["side"]
    surface_input = profile.get("surface_input", "scaled")
    if (
        model != "winding"
        or profile["model"] != model
        or surface_input not in ("raw", "scaled")
        or not profile["layers"]
        or "output_adapter" in profile
        or rank not in (1, 2)
        or not 0 <= steps <= 512
        or not 1 <= side <= 512
        or not len(teacher)
        or teacher.shape != student.shape
        or teacher.shape[1:] != (5, side, side, side)
    ):
        raise ValueError("expected paired Winding calibration maps and base profile")

    # Sample evenly within each calibration window and retain only sufficient
    # statistics. Training memory is bounded independently of cohort size.
    i = np.linspace(0, side**3 - 1, min(side**3, 65536), dtype=int)
    x, y, z = i % side, i // side % side, i // side**2
    d = np.minimum.reduce([x, y, z, side - 1 - x, side - 1 - y, side - 1 - z])
    gram = np.zeros((5, 5))
    rhs = np.zeros((5, 2))
    for reference, candidate in zip(teacher, student, strict=True):
        if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
            raise ValueError("nonfinite calibration maps")
        target = reference[:2].reshape(2, -1)[:, i].astype(float).T
        pred = candidate[:2].reshape(2, -1)[:, i].astype(float).T
        features = _features(pred[:, 0], pred[:, 1], d, side)
        # Use the solver support and emphasize ambiguous band decisions.
        importance = np.where(target[:, 0] >= np.log(0.25), 1.0, 0.1)
        importance[np.abs(target[:, 0] - np.log(0.25)) < 0.0625] = 2.0
        weighted = features.T * importance
        residual = np.clip((target - pred) / [0.02, 0.005], -1, 1)
        gram += weighted @ features
        rhs += weighted @ residual

    gram, rhs = gram / gram[0, 0], rhs / gram[0, 0]
    gram += 0.05 * np.eye(5)
    u, s, vh = np.linalg.svd(np.linalg.solve(gram, rhs), full_matrices=False)
    u, v = u[:, :rank] * np.sqrt(s[:rank]), vh[:rank].T * np.sqrt(s[:rank])
    best, factors = float("inf"), None
    for _ in range(steps + 1):
        qu, su = _quantize(u)
        qv, sv = _quantize(v)
        a, b = qu * su, qv * sv
        w = a @ b.T
        # Weighted MSE up to the constant teacher term. Quantization has
        # unit surrogate derivative for both full-precision shadow factors.
        cost = np.sum(w * (gram @ w - 2 * rhs))
        if cost < best:
            best = cost
            factors = [
                {
                    "u": qu[:, k].tolist(),
                    "v": qv[:, k].tolist(),
                    "scale": float(su[k] * sv[k]),
                }
                for k in range(rank)
            ]
        gradient = gram @ w - rhs
        u -= 0.1 * (gradient @ b)
        v -= 0.1 * (gradient.T @ a)
    layers = json.dumps(
        profile["layers"], allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()
    return {
        "schema": "winding-residual-v1",
        "side": side,
        "surface_input": surface_input,
        "device": profile["device"],
        "checkpoint_sha256": profile["checkpoint_sha256"],
        "accelerate": profile.get("accelerate", False),
        "fp32_qdq": profile.get("fp32_qdq", False),
        "layers_sha256": hashlib.sha256(layers).hexdigest(),
        "windows": len(teacher),
        "steps": steps,
        "factors": factors,
    }
