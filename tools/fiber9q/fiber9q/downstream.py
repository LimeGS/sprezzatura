"""Compare two existing Fiber9Q reconstructions. Never creates a deployment profile.

Run with --bf16 B/run.json --bf16-sha256 SHA_B --candidate Q/run.json
--candidate-sha256 SHA_Q --out comparison.json. Supply both SHA-256 values
out-of-band from the trusted producer. Each run.json has schema
fiber9q-reconstruction-v1, role bf16 or candidate, checkpoint_sha256,
sheet_step, and files (relative paths in FILES mapped to SHA-256).

Each directory contains the exported bundle under model/, a 9 µm CT, the
traces and pair constraints under stream/, a native run/ and verify.stdout.
The producer attests that its traces came from that bundle. This offline
check verifies saved products, not the inference or that causal link.
"""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import quant_replay as replay
from quant_replay import check, digest, read

STAGES = ["prepare", "field", "mesh", "flatten", "render"]
FILES = (
    "ct.npy",
    "model/manifest.json",
    "model/weights.bin",
    "stream/fibres.bin",
    "stream/pairs.bin",
    "verify.stdout",
    "run/RUN.json",
    "run/PLAN.json",
    *(f"run/{name}/receipt.json" for name in STAGES),
)
LIMITS = {**replay.LIMITS["qual"], **replay.LIMITS["winding"]}


def _hash(path):
    check(path.is_file() and path.resolve() == path, f"expected regular file {path}")
    return digest(path)


def _directory(root):
    """Match directory_hash() in engine/src/workflow/recipe.cpp."""
    h = hashlib.sha256(b"sprezzatura-directory-v1\n")
    for p in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        check(not p.is_symlink(), "symlink in stage")
        if not p.is_dir():
            key = p.relative_to(root).as_posix()
            h.update(json.dumps(key, ensure_ascii=False).encode())
            h.update(_hash(p).encode())
    return h.hexdigest()


def _verify(root, files):
    check(files.keys() == set(FILES), "incomplete run inventory")
    for name in FILES:
        check(_hash(root / name) == files[name], f"SHA-256 mismatch for {name}")
    plan, run = read(root / "run/PLAN.json"), read(root / "run/RUN.json")
    check(
        run["schema"] == "sprezzatura-workspace-v1"
        and run["plan_sha256"] == files["run/PLAN.json"]
        and run["recipe_sha256"] == plan["recipe_sha256"]
        and plan["stages"] == STAGES,
        "invalid reconstruction plan",
    )
    previous = files["run/RUN.json"]
    for name in STAGES:
        stage = root / "run" / name
        receipt = read(stage / "receipt.json")
        current = files[f"run/{name}/receipt.json"]
        check(
            read(stage / "COMMITTED") == current
            and receipt["stage"] == name
            and receipt["parent_sha256"] == previous
            and receipt["payload_sha256"] == _directory(stage / "data"),
            f"damaged {name} stage",
        )
        previous = current
        if name == "field":
            check(receipt["result"]["converged"] is True, "solver did not converge")
        if name == "prepare":
            check(receipt["result"]["stencil_rows"] > 0, "no active constraints")
    receipt = read(root / "verify.stdout")
    check(
        receipt["status"] == "COMPLETE"
        and receipt["last_stage"] == "render"
        and receipt["receipt_sha256"] == previous,
        "missing verified render",
    )
    return run, plan


def _source_digest(root, run, files):
    """Replay the native recipe identity for the CT plus pairs route.

    Preserve the coordinator's serialized floating-point numbers. A path in
    the recipe refers to the producer's original canonical location.
    """
    raw = (root / "run/RUN.json").read_text().split('"recipe":', 1)[1]
    recipe, end = json.JSONDecoder().raw_decode(raw)
    check(recipe == run["recipe"], "ambiguous recipe")
    identity = hashlib.sha256(b"sprezzatura-recipe-v1\n")
    identity.update(raw[:end].encode())
    base = Path(run["base"])
    identity.update(json.dumps(str(base), ensure_ascii=False).encode())
    paths = {}
    for key, name in (
        (recipe["ct"], "ct.npy"),
        (recipe["fibres"]["fibre_pairs"], "stream/pairs.bin"),
    ):
        path = base / (key["path"] if isinstance(key, dict) else key)
        encoded = json.dumps(str(path), ensure_ascii=False).encode()
        identity.update(encoded)
        paths[encoded] = files[name]
    for path, sha in sorted(paths.items()):
        identity.update(path)
        identity.update(sha.encode())
    check(
        identity.hexdigest() == run["recipe_sha256"],
        "source bytes differ from solved recipe",
    )


def _recipe(root, run, files, step):
    recipe = run["recipe"]
    check(
        recipe["schema"] == "sprezzatura-native-v1"
        and recipe["frame"].strip()
        and recipe["calibration"].strip()
        and math.isfinite(step)
        and step > 0
        and recipe["sheet_step"] == step
        and math.isfinite(recipe["surface"]["level"])
        and recipe["surface"].get("flattening", "lscm") in ("lscm", "slim"),
        "invalid native recipe or sheet step",
    )
    fibres = recipe["fibres"]
    # Canonicalize only per-run filenames. Preserve all physical parameters,
    # observation settings, solver controls and surface choices for comparison.
    for container, key, name in (
        (recipe, "ct", "ct.npy"),
        (fibres, "fibre_pairs", "stream/pairs.bin"),
    ):
        spec = container[key]
        if isinstance(spec, dict):
            check(
                set(spec) <= {"path", "sha256"}
                and spec.get("sha256", files[name]) == files[name],
                f"unbound input {name}",
            )
            spec = spec["path"]
        check(
            (Path(run["base"]) / spec) in (root / name, Path(run["base"]) / name),
            f"wrong input {name}",
        )
        container[key] = name
    shape = recipe["grid"]["shape_zyx"]
    source = recipe.get("map_grid", recipe["grid"])
    physical = recipe.get("ct_grid", source)
    origin = physical.get("origin_xyz", [0, 0, 0])
    ct = np.load(root / "ct.npy", mmap_mode="r", allow_pickle=False)
    check(
        physical["spacing_xyz"] == fibres["spacing_um"] == [9, 9, 9]
        and origin == fibres.get("origin_um", [0, 0, 0])
        and len(origin) == 3
        and all(map(math.isfinite, origin))
        and ct.dtype == np.uint8
        and ct.ndim == 3
        and ct.flags.c_contiguous
        and ("ct_grid" in recipe or list(ct.shape) == source["shape_zyx"]),
        "CT and trace lattice must agree at 9 um",
    )
    field = np.load(
        root / "run/field/data/field.npy", mmap_mode="r", allow_pickle=False
    )
    check(list(field.shape) == shape, "field grid mismatch")
    path = root / "stream/pairs.bin"
    size = path.stat().st_size
    with path.open("rb") as f:
        check(
            f.read(8) == b"SPZPAIR1" and size > 8 and (size - 8) % 32 == 0,
            "missing or damaged fibre pairs",
        )
    return recipe


def _load(path, pin, role):
    path = Path(path).resolve(strict=True)
    root = path.parent
    check(_hash(path) == pin, f"{role} run manifest SHA-256 mismatch")
    manifest = read(path)
    check(
        manifest["schema"] == "fiber9q-reconstruction-v1"
        and manifest["role"] == role
        and re.fullmatch("[0-9a-f]{64}", manifest["checkpoint_sha256"]),
        "invalid run identity",
    )
    files = manifest["files"]
    run, plan = _verify(root, files)
    check(plan["inputs"] == 2, "expected a self-contained CT and pairs reconstruction")
    _source_digest(root, run, files)
    recipe = _recipe(root, run, files, manifest["sheet_step"])
    model = read(root / "model/manifest.json")
    check(
        model["schema"] == "fiber9q-v1"
        and model["model"] == "fiber9q"
        and model["voxel_size_um"] == 9
        and model["batch"] == 1
        and model["checkpoint_sha256"] == manifest["checkpoint_sha256"]
        and model["weights_sha256"] == files["model/weights.bin"],
        "bundle identity mismatch",
    )
    quantized = {
        o["id"]: o["precision"]
        for o in model["ops"]
        if o["precision"] in ("fp8", "nvfp4")
    }
    check(
        bool(quantized) == (role == "candidate")
        and (role != "bf16" or model["profile"] == {})
        and all(
            model["profile"][k]["weights"] == model["profile"][k]["activations"] == fmt
            for k, fmt in quantized.items()
        ),
        "profile does not match role",
    )
    identity = {
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "ct_sha256": files["ct.npy"],
        "coordinator_sha256": run["executable_sha256"],
        "recipe": recipe,
        "config": model["config"],
        "side": model["side"],
        "graph": [
            {k: v for k, v in o.items() if k not in ("precision", "activation_clip")}
            for o in model["ops"]
        ],
    }
    return root, identity, files


def compare(bf16, bf16_sha256, candidate, candidate_sha256):
    """Authenticate existing outputs, stage only derived files, then recheck inputs."""
    a, identity, left = _load(bf16, bf16_sha256, "bf16")
    b, other, right = _load(candidate, candidate_sha256, "candidate")
    check(
        identity == other,
        "control and candidate inputs, checkpoint, recipe or graph differ",
    )
    check(
        a != b and left["model/weights.bin"] != right["model/weights.bin"],
        "expected different precision exports",
    )
    recipe = identity["recipe"]
    with TemporaryDirectory(prefix="fiber9q-compare-") as tmp:
        products = []
        for i, root in enumerate((a, b)):
            work = Path(tmp) / str(i)
            work.mkdir()
            for name in ("stream", "run"):
                (work / name).symlink_to(root / name, target_is_directory=True)
            products.append(replay.products(work, "qual", recipe["sheet_step"], True))
        metrics = replay.compare(*products, recipe)
        failed = replay.violations(metrics, LIMITS)
    for root, files in ((a, left), (b, right)):
        _verify(root, files)
    return {
        "schema": "fiber9q-downstream-comparison-v1",
        "passed": not failed,
        "deployable": False,
        "scope": "offline-products-only",
        "bf16_sha256": bf16_sha256,
        "candidate_sha256": candidate_sha256,
        "inputs": identity,
        "limits": LIMITS,
        "metrics": metrics,
        "violations": failed,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bf16", "bf16-sha256", "candidate", "candidate-sha256", "out"):
        parser.add_argument("--" + key, required=True)
    args = vars(parser.parse_args(argv))
    out = Path(args.pop("out"))
    report = compare(**args)
    replay.write(out, report)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
