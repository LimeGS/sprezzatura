"""Compare both CT scales at fixed Winding BF16. Never exports a precision profile."""

import argparse
import hashlib
import itertools
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np

if __package__:
    from . import quant_replay
    from .quant_pipeline import check, check_surface_input, digest, read, save
else:
    import quant_replay
    from quant_pipeline import check, check_surface_input, digest, read, save

SCALES = ("scaled", "raw")
SUPPORT_LOGIT = np.float32(-1.38629436)


def compare(a, b, pitch):
    """Estimate spacing from the phase gradient on shared interior support."""
    check(a.shape == b.shape and a.ndim == 4 and a.shape[0] == 5, "invalid maps")
    check(np.isfinite(a).all() and np.isfinite(b).all(), "nonfinite maps")
    check(math.isfinite(pitch) and pitch > 0, "invalid sample pitch")
    old, new = a[0] >= SUPPORT_LOGIT, b[0] >= SUPPORT_LOGIT
    common = old & new
    delta = a[1][common].astype(float) - b[1][common]
    counts = {"scaled": int(old.sum()), "raw": int(new.sum())}
    size = sum(counts.values())
    result = {
        "support_voxels": counts,
        "band_dice": 2 * delta.size / size if size else None,
        "common": delta.size,
        "phase_mae_turns": float(np.mean(abs(delta))) if delta.size else None,
    }

    # Discard one-sided differences on the crop boundary and stationary points.
    core = (slice(1, -1),) * 3
    gradients = {}
    usable = common[core].copy()
    for name, maps in zip(SCALES, (a, b), strict=True):
        phase = maps[1].astype(float)
        squared = np.zeros_like(phase)
        for axis in range(3):
            squared += np.gradient(phase, axis=axis) ** 2
        gradients[name] = np.sqrt(squared[core])
        usable &= gradients[name] > 0
    n = int(usable.sum())
    result["spacing_samples"] = n
    result["median_spacing_um"] = {
        name: float(np.median(pitch / g[usable])) if n else None
        for name, g in gradients.items()
    }
    return result


def arms(a, b, ablate):
    # Bit order is band, phase, then the three normal channels together.
    for code in itertools.product((0, 1), repeat=3):
        if code == (0, 0, 0):
            yield "000", a
        elif code == (1, 1, 1):
            yield "111", b
        elif ablate:
            i, j, k = code
            m = (a, b)
            yield f"{i}{j}{k}", np.concatenate([m[i][:1], m[j][1:2], m[k][2:]])


def check_level(recipe):
    surface = recipe.get("surface", {})
    level = surface.get("level")
    check(
        type(level) in (int, float)
        and math.isfinite(level)
        and "turn" not in surface
        and "map_grid" not in recipe,
        "diagnostic requires a direct surface level on the solve grid",
    )


def check_probe(surface):
    check(
        surface.get("flattening", "lscm") in ("lscm", "slim")
        and "spiral" not in surface
        and surface.get("seed", "lscm") == "lscm"
        and surface.get("iterations", 200) == 200
        and surface.get("rtol", 1e-6) == 1e-6,
        "UV probe requires LSCM or default CPU SLIM",
    )


PHASE_FIELDS = ("phase", "grad_phi_xyz", "normal_xyz")


def phase_arms(a, b):
    """Swap tile fields after normal orientation. Keep band and axes fixed."""
    for bits in itertools.product((0, 1), repeat=3):
        if all(bits) or not any(bits):
            continue  # These are the two unmodified parent tiles.
        arrays = dict(a)
        for field, bit in zip(PHASE_FIELDS, bits, strict=True):
            if bit:
                arrays[field] = b[field]
        yield "".join(map(str, bits)), arrays


def split_phase(args, recipe, sign, out):
    results = {}
    for base, first, second in (("scaled", "000", "010"), ("raw", "101", "111")):
        with (
            np.load(out / first / "tile.npz") as a,
            np.load(out / second / "tile.npz") as b,
        ):
            parents = dict(a), dict(b)
        for code, arrays in phase_arms(*parents):
            name = f"{base}-{code}"
            quant_replay.stage_arrays(out / name, recipe, arrays, sign)
            results[name] = reconstruct(args, recipe, out / name)
    return results


def reconstruct(args, recipe, root):
    result = {}
    for action, flags in (("run", ["--config", root / "recipe.json"]), ("verify", [])):
        proc = subprocess.run(
            [args.coordinator.resolve(), action, *flags, "--output", root / "run"],
            cwd=root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
        )
        (root / f"{action}.stderr").write_bytes(proc.stderr)
        if proc.returncode:
            result.update(
                status=f"{action}_failed",
                reason=proc.stderr.decode(errors="replace")[-500:],
            )
            break
    else:
        result["status"] = "verified"

    field_dir = root / "run/field/data"
    if (field_dir / "observed.npy").exists() and (field_dir / "field.npy").exists():
        mask = np.load(field_dir / "observed.npy").astype(bool)
        field = np.load(field_dir / "field.npy")[mask]
        result["observed"] = int(mask.sum())
        result["field_sha256"] = digest(field_dir / "field.npy")
        result["above_level"] = int((field > recipe["surface"]["level"]).sum())
        if field.size:
            result["range"] = [float(field.min()), float(field.max())]
    mesh = root / "run/mesh/data/mesh.obj"
    if mesh.is_file():
        result["mesh_sha256"] = digest(mesh)
    if args.uv_probe and mesh.is_file():
        method = recipe["surface"].get("flattening", "lscm")
        cmd = [args.uv_probe.resolve(), mesh]
        if method == "slim":
            cmd.append("--slim")
        probe = subprocess.run(cmd, capture_output=True, check=False)
        if probe.returncode not in (0, 2):
            raise RuntimeError(probe.stderr.decode(errors="replace")[-500:])
        result["uv_probe"] = json.loads(probe.stdout)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "checkpoint", "cube", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--side", type=int, required=True)
    parser.add_argument("--center-side", type=int)
    parser.add_argument("--spacing-um", type=float, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--coordinator", type=Path)
    parser.add_argument("--uv-probe", type=Path)
    parser.add_argument("--ablate", action="store_true")
    parser.add_argument(
        "--split-phase",
        action="store_true",
        help="also swap tile fields after normal orientation",
    )
    args = parser.parse_args(argv)
    check(not args.split_phase or args.ablate, "phase split requires --ablate")
    check(bool(args.plan) == bool(args.coordinator), "need both plan and coordinator")
    check(args.plan or not (args.ablate or args.uv_probe), "diagnostics require a plan")
    side = args.side
    n = side if args.center_side is None else args.center_side
    check(
        32 <= side <= 512 and side % 16 == 0 and 3 <= n <= side and (side - n) % 2 == 0,
        "invalid crop",
    )
    check(args.cube.stat().st_size == side**3, "expected one uint8 CT cube")
    paths = {
        key: p
        for key, p in vars(args).items()
        if isinstance(p, Path) and key != "output"
    }
    hashes = {key: digest(p) for key, p in paths.items()}
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    d = (side - n) // 2
    crop = (slice(d, d + n),) * 3
    ct = np.fromfile(args.cube, "u1").reshape((side,) * 3)
    maps = []
    for name in SCALES:
        path = out / f"{name}.bin"
        cmd = [
            args.binary.resolve(),
            args.device,
            "winding",
            args.checkpoint,
            str(side),
            "bf16",
        ]
        with args.cube.open("rb") as src, path.open("xb") as dst:
            result = subprocess.run(
                cmd,
                stdin=src,
                stdout=dst,
                stderr=subprocess.PIPE,
                text=True,
                env=dict(os.environ, SPREZZATURA_NN_SURFACE_INPUT=name),
                check=False,
            )
        (out / f"{name}.log").write_text(result.stderr)
        if result.returncode:
            raise RuntimeError(result.stderr[-1000:])
        check_surface_input(result.stderr, name)
        check(path.stat().st_size == 20 * side**3, "wrong native map size")
        tensor = np.memmap(path, mode="r", dtype="=f4", shape=(5, side, side, side))
        maps.append(tensor[(slice(None), *crop)])
    report = {
        "model": "winding",
        "precision": "bf16",
        "device": args.device,
        "inputs_sha256": hashes,
        "side": side,
        "center_side": n,
        "spacing_um": args.spacing_um,
        "ct_std": float(ct.std(ddof=1)),
        "center_sha256": hashlib.sha256(ct[crop].tobytes()).hexdigest(),
        "maps_sha256": {k: digest(out / f"{k}.bin") for k in SCALES},
        "comparison": compare(*maps, args.spacing_um),
    }
    if args.plan:
        plan = read(args.plan)
        recipe = dict(plan["recipe"], ct=str(out / "ct.npy"))
        check_level(recipe)
        if args.uv_probe:
            check_probe(recipe["surface"])
        grid = recipe["grid"]
        check(
            grid["spacing_xyz"] == [args.spacing_um] * 3
            and grid["shape_zyx"] == [n] * 3,
            "plan grid mismatch",
        )
        check(
            plan["tile_sign"] in (-1, 1) and plan.get("overlap_power", 1) == 1,
            "invalid single-tile settings",
        )
        np.save(out / "ct.npy", ct[crop])
        report["heads"] = ["band", "phase", "normal"]
        sign = plan["tile_sign"]
        report["reconstructions"] = {}
        for code, m in arms(*maps, args.ablate):
            quant_replay.stage_tile(out / code, recipe, m, sign, 1)
            report["reconstructions"][code] = reconstruct(args, recipe, out / code)
        if args.split_phase:
            report["phase_fields"] = PHASE_FIELDS
            report["phase_ablations"] = split_phase(args, recipe, sign, out)
    check(all(digest(p) == hashes[key] for key, p in paths.items()), "an input changed")
    save(out / "comparison.json", report)
    print(out / "comparison.json")


if __name__ == "__main__":
    main()
