"""Compare standalone drift correction with the installed scientific CLI."""

import argparse
import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from winding_field.correction_workflow import correct_field, load_correction

# Same absolute threshold as the frozen robust lattice and CI in native/correction.cpp.
ATOL = 1e-8


def pin(path: Path) -> dict:
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def helical(count: int):
    # Unequal physical axes, a hole that cuts only some fibres and a local outlier.
    origin = [-20.0, -22.0, -8.0]
    spacing = [1.25, 1.0, 0.5]
    axis = [[0.0, 0.0, -8.0], [0.0, 0.0, 0.0]]
    z, y, x = np.indices((17, 45, 33))
    radius = np.hypot(origin[0] + x * spacing[0], origin[1] + y * spacing[1])
    field = 2 * (radius / 4 + 0.015 * z)
    field[:, 21, 26] += 1.8 * np.sign(z[:, 21, 26] - 8)
    mask = np.ones(field.shape, bool)
    mask[7:9, 25:34, 22:28] = False
    # Left-handed helices. The angle crosses the branch cut on a subset of the fibres.
    chains = []
    rng = np.random.default_rng(42)
    for i in range(count):
        theta = rng.uniform(-np.pi, np.pi) + np.linspace(0, 1.25, 100)
        r = 4 * (3 + (i // 2) % 2 - theta / (2 * np.pi))
        line = np.column_stack(
            (r * np.cos(theta), r * np.sin(theta), np.linspace(-8, 0, 100))
        )
        chains.append((i, line))
    return origin, spacing, axis, field, mask, chains


def axial(count: int):
    # After eliminating piece offsets the affine design has no transverse information.
    # Unequal physical axes, a hole that cuts only some fibres and a training outlier.
    origin = [-4.0, 2.0, -8.0]
    spacing = [1.5, 1.0, 0.5]
    axis = [[-4.0, 2.0, -8.0], [-4.0, 2.0, 0.0]]
    z, y, x = np.indices((17, 12, 10))
    field = 2 * (1.5 * x + (0.03 + 0.002 * x - 0.001 * y) * z)
    field[:, 3, 3] += 1.8 * np.sign(z[:, 3, 3] - 8)
    mask = np.ones(field.shape, bool)
    mask[7:9, 5:8, 4:7] = False
    chains = [
        (i, np.array([[1.5 * (1 + i // 10) - 4, 3 + i % 10, h] for h in (-8.0, 0.0)]))
        for i in range(count)
    ]
    return origin, spacing, axis, field, mask, chains


def case(
    root: Path, binary: Path, model: str, seed: int, count: int, parallel: bool
) -> float:
    origin, spacing, axis, field, mask, chains = (axial if parallel else helical)(count)
    z, y, x = np.indices(field.shape)
    np.save(root / "field.npy", field)
    np.save(root / "mask.npy", mask)
    np.save(
        root / "chains.npy", np.array([[i, *p] for i, line in chains for p in line])
    )
    settings = {
        "seed": seed,
        "model": model,
        "fibre_step_um": 0.5,
        "fibre_r_min_um": 0.1,
        "lattice_spacing_um": 4,
        "support_weight": 0.1,
        "lags_um": [1.25, 0.5, 12 if parallel else 100, 2],
        "decision_lag_um": 1,
        "bootstrap": 100,
    }
    common = {"h": -1, "umbilicus": axis, "sheet_step": 2}
    request = {
        **common,
        "field": {
            "kind": "npy",
            **pin(root / "field.npy"),
            "mask": pin(root / "mask.npy"),
        },
        "geometry": {
            "frame": "um",
            "voxel_um": 1.0,
            "origin_xyz": origin,
            "spacing_xyz": spacing,
            "shape_zyx": list(field.shape),
            "sheet_step": 2.0,
        },
    }
    reference = root / "reference"
    correct_field(
        request,
        reference,
        chains=chains,
        chains_identity={"source": "synthetic"},
        settings=settings,
    )
    recipe = {
        **common,
        "origin_xyz_um": origin,
        "spacing_xyz_um": spacing,
        "field": "field.npy",
        "mask": "mask.npy",
        "chains": "chains.npy",
        "settings": settings,
        "apply": count >= 60,
    }
    config = root / "config.json"
    config.write_text(json.dumps(recipe))
    native = root / "native"
    args = [
        str(binary),
        "correct-field",
        "--config",
        str(config),
        "--output",
        str(native),
    ]
    subprocess.run(
        args, check=True, stdout=subprocess.PIPE, env={"PATH": "/nonexistent"}
    )
    check = unittest.TestCase()
    left, right = [
        json.loads((p / "SATISFACTION.json").read_text()) for p in (reference, native)
    ]
    check.assertEqual(left["status"], "GAIN" if count >= 60 else "NO_GAIN")
    check.assertEqual(left["status"], right["status"])
    check.assertIs(right["physical_acceptance"], False)
    for group, keys in [
        ("train", ("chains", "samples")),
        ("held_out", ("chains", "samples")),
        ("gather", ("chains", "resampled", "samples", "dropped_by_cuts")),
    ]:
        for key in keys:
            check.assertEqual(left[group][key], right[group][key], (group, key))
    check.assertGreater(right["gather"]["invalid"], 0)
    check.assertEqual(right["gather"]["invalid"], left["gather"]["invalid_w"])
    expected, observed = [
        load_correction(path, request, allow_no_gain=True)
        for path in (reference, native)
    ]
    check.assertEqual(right["decision"]["lag_um"], settings["decision_lag_um"])
    check.assertEqual(right["correction_sha256"], observed.sha256)
    scores = [
        json.loads((p / "CORRECTION.json").read_bytes())["score"]["lags"]
        for p in (reference, native)
    ]
    for a, b in zip(*scores, strict=True):
        for key in ("lag", "lag_samples", "chains", "pairs", "replicates"):
            check.assertEqual(a[key], b[key], key)
        for key in ("median_before", "median_after", "difference", "ci95"):
            check.assertEqual(key in a, key in b)
            if key in a:
                np.testing.assert_allclose(
                    a[key], b[key], rtol=0, atol=ATOL, err_msg=key
                )
    a, b = expected.values(z, y, x), observed.values(z, y, x)
    np.testing.assert_allclose(a, b, rtol=0, atol=ATOL)
    if model == "lattice":
        np.testing.assert_array_equal(
            np.load(reference / "support.npy"), np.load(native / "support.npy")
        )
    if recipe["apply"]:
        np.testing.assert_allclose(
            np.load(native / "corrected.npy"), field + 2 * a, rtol=0, atol=2 * ATOL
        )
    else:
        check.assertFalse((native / "corrected.npy").exists())
        with check.assertRaises(ValueError):
            load_correction(native, request)
        recipe["apply"] = True
        config.write_text(json.dumps(recipe))
        args[-1] = str(root / "rejected")
        rejected = subprocess.run(
            args, check=False, capture_output=True, env={"PATH": "/nonexistent"}
        )
        check.assertNotEqual(rejected.returncode, 0)
        check.assertIn(b"NO_GAIN", rejected.stderr)
        check.assertFalse(Path(args[-1]).exists())
    return float(np.max(np.abs(a - b)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument(
        "--axial",
        action="store_true",
        help="Probe parallel chains with the same absolute bound",
    )
    options = parser.parse_args()
    failures = []
    for model in ("affine", "lattice"):
        for seed, count in [(0, 58), (42, 60), (2**32 + 1, 80)]:
            with tempfile.TemporaryDirectory() as tmp:
                try:
                    error = case(
                        Path(tmp),
                        options.binary.resolve(strict=True),
                        model,
                        seed,
                        count,
                        options.axial,
                    )
                except AssertionError as exc:
                    exc.add_note(f"{model} seed={seed} chains={count}")
                    failures.append(exc)
                    continue
                print(
                    json.dumps(
                        {
                            "model": model,
                            "seed": seed,
                            "chains": count,
                            "max_abs_sheets": error,
                        }
                    )
                )
    if failures:
        raise ExceptionGroup(
            "Drift corrections outside the comparison contract", failures
        )
