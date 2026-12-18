"""Replay a native workflow with BF16 and one validated profile in fresh roots."""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

OFFLINE = Path(
    os.getenv(
        "SPREZZATURA_QUANT_OFFLINE",
        Path(__file__).resolve().parents[2] / "build/cpp/quant-offline",
    )
).resolve()


LIMITS = {
    "qual": {
        "max_length_loss": 0.005,
        "max_extra_traces": 0.01,
        "max_distance_samples": 1.0,
        "max_link_change": 0.005,
    },
    "winding": {
        "max_level_change": 0.001,
        "max_phase_mae": 0.005,
        "min_coverage_dice": 0.995,
        "max_distance_um": 1.0,
        "max_area_change": 0.01,
    },
}
PROFILE = "SPREZZATURA_NN_PRECISION_PROFILE"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)


def obj(path, target, uv=False):
    """Convert native indexed triangular OBJ with one optional UV per vertex."""
    vertices, coords, faces = [], [], []
    with path.open() as lines:
        for line in lines:
            tag, *values = line.split()
            if tag in ("v", "vt"):
                check(len(values) == (3 if tag == "v" else 2), "invalid OBJ coordinate")
                (vertices if tag == "v" else coords).append(list(map(float, values)))
            else:
                check(tag == "f" and len(values) == 3, "expected a native triangle")
                face = []
                for token in values:
                    parts = token.split("/")
                    check(
                        len(parts) == 1 or parts == [parts[0], parts[0]],
                        "unaligned UV index",
                    )
                    face.append(int(parts[0]) - 1)
                faces.append(face)
    check(not uv or len(vertices) == len(coords), "missing UV coordinates")
    with target.open("xb") as f:
        np.savez(f, vertices_xyz=vertices, uv=coords, faces=faces)


def products(root, model, step, solve):
    files = {"fibres": root / "stream/fibres.bin"} if model == "qual" else {}
    if not solve:
        return files
    run = root / "run"
    field = run / "field/data"
    flat = run / "flatten/data"
    values = np.load(field / "field.npy", allow_pickle=False)
    mask = np.load(field / "observed.npy", allow_pickle=False)
    check(
        mask.shape == values.shape
        and mask.dtype.kind == "b"
        and np.isfinite(values[mask]).all(),
        "invalid field support",
    )
    # Express field differences in turns, preserving the common physical frame.
    np.save(root / "supported.npy", np.where(mask, values / step, np.nan))
    obj(run / "mesh/data/mesh.obj", root / "surface.npz")
    obj(flat / "uv.obj", root / "uv.npz", uv=True)
    np.savez(
        root / "grid.npz",
        points_xyz=np.load(flat / "xyz.npy", allow_pickle=False),
        valid=np.load(flat / "mask.npy", allow_pickle=False),
    )
    return dict(
        **files,
        field=root / "supported.npy",
        mesh=root / "surface.npz",
        uv=root / "uv.npz",
        grid=root / "grid.npz",
    )


def violations(results, limits):
    failed = []

    def require(ok, reason):
        if not ok:
            failed.append(reason)

    if "fibres" in results:
        groups = results["fibres"]["families"]
        require(any(g["reference_traces"] for g in groups), "no reference fibres")
        for i, family in enumerate(groups):
            if not family["reference_traces"] and not family["candidate_traces"]:
                continue
            for key, threshold in (
                ("length_loss_fraction", "max_length_loss"),
                ("excess_trace_fraction", "max_extra_traces"),
                ("hausdorff_p95", "max_distance_samples"),
            ):
                require(
                    family[key] is not None and family[key] <= limits[threshold],
                    f"family {i} {key}",
                )
            for key in ("broken_link_fraction", "merged_link_fraction"):
                if key in family:
                    require(
                        family[key] is not None
                        and family[key] <= limits["max_link_change"],
                        f"family {i} {key}",
                    )
        if "field" not in results:
            return failed
    field = results["field"]
    require(field.get("half_turn_exceedances", 0) == 0, "field exceeds half a turn")
    shared = field["common_voxels"]
    denom = 2 * shared + field["lost_voxels"] + field["gained_voxels"]
    require(
        shared and 2 * shared / denom >= limits["min_coverage_dice"], "field support"
    )
    for key, threshold in (
        ("level_change_fraction", "max_level_change"),
        ("mae_turns", "max_phase_mae"),
    ):
        require(field[key] is not None and field[key] <= limits[threshold], key)
    for product in ("mesh", "uv"):
        item = results[product]
        a, b = item["reference_topology"], item["candidate_topology"]
        require(a["euler"] == b["euler"], f"{product} Euler characteristic")
        for key in (
            "nonmanifold_edges",
            "zero_area_faces",
            "negative_orientation_faces",
        ):
            require(b.get(key, 0) <= a.get(key, 0), f"{product} {key}")
        require(
            item["reference_area"] > 0
            and abs(item["candidate_area"] / item["reference_area"] - 1)
            <= limits["max_area_change"],
            f"{product} area change",
        )
    grid = results["grid"]
    require(
        grid["coverage_dice"] is not None
        and grid["coverage_dice"] >= limits["min_coverage_dice"],
        "raster coverage",
    )
    for key, value in (
        ("mesh", results["mesh"]["hausdorff_p95"]),
        ("grid", grid["hausdorff_p95"]),
        ("paired", grid["paired_p95"]),
    ):
        require(
            value is not None and value <= limits["max_distance_um"], f"{key} distance"
        )
    return failed


def uv_area_error(path):
    """Local area ratios after removal of a uniform change of UV scale."""
    with np.load(path, allow_pickle=False) as mesh:
        faces = mesh["faces"]
        p, q, r = mesh["vertices_xyz"][faces].transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(q - p, r - p), axis=1)
        a, b, c = mesh["uv"][faces].transpose(1, 0, 2)
        u, v = b - a, c - a
        uv = abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    valid = area > 0
    if not valid.any() or not uv[valid].sum():
        return None
    factor = area[valid].sum() / uv[valid].sum()
    return float(np.quantile(abs(factor * uv[valid] / area[valid] - 1), 0.95))


def compare(a, b, recipe):
    metrics = {}
    for kind, reference in a.items():
        process = subprocess.run(
            [OFFLINE, "geometry", kind, reference, b[kind]],
            capture_output=True,
            check=False,
        )
        check(process.returncode == 0, process.stderr.decode(errors="replace"))
        metrics[kind] = json.loads(process.stdout)
    if "field" in metrics:
        uv = metrics["uv"]
        uv["reference_relative_area_error_p95"] = uv_area_error(a["uv"])
        uv["candidate_relative_area_error_p95"] = uv_area_error(b["uv"])
        surface = recipe["surface"]
        if "level" in surface:
            level = float(surface["level"]) / float(recipe["sheet_step"])
            changes = 0
            for x, y in zip(
                *(np.load(p["field"], mmap_mode="r") for p in (a, b)), strict=True
            ):
                common = np.isfinite(x) & np.isfinite(y)
                changes += int((((x > level) != (y > level)) & common).sum())
            metrics["field"].update(isolevel_turns=level, isolevel_side_changes=changes)
    return metrics


def _tile(maps, pitch):
    """Approximate ratio-one FieldNode export for offline search on one window."""
    check(np.isfinite(maps).all(), "nonfinite winding map")
    with np.errstate(over="ignore"):
        probability = 1 / (1 + np.exp(-maps[0]))
    phase = maps[1]
    gradient = np.stack(np.gradient(phase.astype(float), pitch)[::-1], axis=-1)
    normal = np.moveaxis(maps[2:], 0, -1)
    normal = (
        normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)
    ).astype(float)
    norm = np.linalg.norm(normal, axis=-1, keepdims=True)
    normal /= np.where(norm > 1e-8, norm, 1)
    normal[norm[..., 0] <= 1e-8] = 0
    # Match the native radius-four Gaussian and nearest border extension.
    weights = np.exp(-0.5 * np.arange(-4, 5) ** 2)
    weights /= weights.sum()
    smooth = gradient
    for axis in range(3):
        pad = [(0, 0)] * 4
        pad[axis] = (4, 4)
        rows = np.lib.stride_tricks.sliding_window_view(
            np.pad(smooth, pad, mode="edge"), 9, axis=axis
        )
        smooth = rows @ weights
    dot = np.sum(smooth * normal, axis=-1)
    flip = np.sum(np.maximum(probability, 1e-3) * dot) < 0
    normal[np.where(abs(dot) > 1e-6, dot < 0, flip)] *= -1
    side = phase.shape[0]
    coords = np.arange(side) + 0.5
    ramp = np.clip(
        np.minimum(coords, side - coords) / np.clip(side / 4, 1, 16), 1e-3, 1
    )
    feather = ramp[:, None, None] * ramp[None, :, None] * ramp
    return {
        "surface_prob": probability.astype("<f4"),
        "phase": phase.astype("<f4"),
        "grad_phi_xyz": gradient,
        "normal_xyz": normal.astype("<f4"),
        "feather": feather.astype("<f4"),
    }


def stage_tile(root, recipe, maps, sign, power):
    """Write one Winding tile and the native solve inputs for an offline diagnostic."""
    arrays = _tile(maps, recipe["grid"]["spacing_xyz"][0])
    if power == 2:
        arrays["feather"] *= arrays["feather"]
    stage_arrays(root, recipe, arrays, sign)


def stage_arrays(root, recipe, arrays, sign):
    """Stage already oriented arrays, preserving the exact gradient and sign."""
    grid = recipe["grid"]
    spacing = grid["spacing_xyz"]
    shape = tuple(grid["shape_zyx"])
    root.mkdir()
    tile = root / "tile.npz"
    np.savez(tile, **arrays)
    manifest = root / "manifest.json"
    write(
        manifest,
        {
            "schema": "winding-tiles-v1",
            "frame": recipe["frame"],
            "spacing_xyz": spacing,
            "voxel_um": spacing[0],
            "tile_signs": [sign],
            "tiles": [
                {
                    "id": "sample",
                    "origin_xyz": grid.get("origin_xyz", [0, 0, 0]),
                    "shape_zyx": shape,
                    "path": tile.name,
                    "sha256": digest(tile),
                }
            ],
        },
    )
    write(root / "recipe.json", dict(recipe, winding_manifest=str(manifest)))


def score_maps(binary, plan, raw, reference, candidate, output):
    """Score a pair of offline Winding maps. Never creates a deployment profile."""
    binary = Path(binary).resolve(strict=True)
    output = Path(output).resolve()
    recipe = dict(plan["recipe"])
    grid = recipe["grid"]
    shape = tuple(grid["shape_zyx"])
    spacing = grid["spacing_xyz"]
    step = float(recipe["sheet_step"])
    side = shape[0]
    sign = plan["tile_sign"]
    power = plan.get("overlap_power", 1)
    check(type(power) is int and power in (1, 2), "invalid overlap power")
    check(
        shape == (side,) * 3
        and side >= 2
        and candidate.shape == reference.shape == (5, *shape),
        "need same-sized single-window Winding maps",
    )
    check(
        len(spacing) == 3
        and len(set(spacing)) == 1
        and math.isfinite(spacing[0])
        and spacing[0] > 0,
        "need positive isotropic spacing",
    )
    check(
        sign in (-1, 1) and math.isfinite(step) and step > 0,
        "invalid gauge or sheet step",
    )
    check(
        "level" in recipe["surface"]
        and recipe["surface"].get("flattening", "lscm") != "spiral"
        and "map_grid" not in recipe,
        "need unit reduction, explicit isolevel and indexed UV export",
    )
    ct = np.fromfile(raw, dtype=np.uint8).reshape(shape)
    output.mkdir(exist_ok=False)
    np.save(output / "ct.npy", ct)
    recipe["ct"] = str(output / "ct.npy")
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPREZZATURA_NN_")}
    exported = []
    for label, maps in (("bf16", reference), ("candidate", candidate)):
        root = output / label
        stage_tile(root, recipe, maps, sign, power if label == "candidate" else 1)
        for action, args in (
            ("run", ["--config", root / "recipe.json"]),
            ("verify", []),
        ):
            with (root / (action + ".stderr")).open("xb") as err:
                result = subprocess.run(
                    [binary, action, *args, "--output", root / "run"],
                    cwd=root,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=err,
                    check=False,
                )
            if result.returncode:
                reason = (root / (action + ".stderr")).read_text(errors="replace")[
                    -500:
                ]
                if label == "bf16":
                    raise ValueError(
                        f"reference reconstruction failed in {action}: {reason}"
                    )
                return {
                    "passed": False,
                    "penalty": 2.0,
                    "violations": [f"candidate reconstruction failed in {action}"],
                    "metrics": {},
                    "reason": reason,
                }
        exported.append(products(root, "winding", step, True))
    metrics = compare(*exported, recipe)
    limits = LIMITS["winding"]
    failed = violations(metrics, limits)
    field, grid = metrics["field"], metrics["grid"]
    common = field["common_voxels"]
    dice = (
        2 * common / (2 * common + field["lost_voxels"] + field["gained_voxels"])
        if common
        else 0.0
    )
    penalty = max(
        (field["level_change_fraction"] or 0) / limits["max_level_change"],
        (field["mae_turns"] or 0) / limits["max_phase_mae"],
        (1 - min(dice, grid["coverage_dice"] or 0)) / (1 - limits["min_coverage_dice"]),
        max(
            metrics["mesh"]["hausdorff_p95"] or 0,
            grid["hausdorff_p95"] or 0,
            grid["paired_p95"] or 0,
        )
        / limits["max_distance_um"],
        *(
            abs(metrics[k]["candidate_area"] / metrics[k]["reference_area"] - 1)
            / limits["max_area_change"]
            for k in ("mesh", "uv")
            if metrics[k]["reference_area"]
        ),
        2.0 if failed else 0.0,
    )
    return {
        "passed": not failed,
        "penalty": penalty,
        "violations": failed,
        "metrics": metrics,
    }


def stream_audit(root, model, receipt, manifest=None):
    """Count actual network use. One replay process serves one device in batches of one."""
    if model == "qual":
        n = receipt["windows"]["predicted"]
        edges = 0
        log = (root / "fibres.stderr").read_bytes()
        marker = b"Qual adaptive BF16 retry"
    else:
        stream = read(root / "winding.stdout")
        sync = read(manifest)["sync"]
        check(
            stream["status"] == "READY"
            and stream["windows_kept"] == 0
            and stream["windows_inferred"] == stream["windows"] == sync["tile_count"]
            and 0 <= stream["air_windows"] <= stream["windows"]
            and stream["sync"] == sync,
            "invalid winding stream counts",
        )
        n = stream["windows_inferred"] - stream["air_windows"]
        # Native synchronisation creates an edge only for nonzero coupling
        # of overlapping tiles with nonzero probability on shared samples.
        edges = sync["overlap_edges"]
        log = (root / "winding.stderr").read_bytes()
        marker = b"Winding adaptive BF16 retry"
    retries = log.count(marker)
    protected = log.count(b"Winding protected BF16 pass")
    check(0 <= retries <= n and 0 <= protected <= n, "invalid BF16 worker counts")
    return {
        "predicted": n,
        "fallback_count": retries,
        "fallback_fraction": retries / n if n else None,
        "accepted_count": n - retries,
        "protected_passes": protected,
        "overlap_edges": edges,
    }


def stream_violations(config, runs):
    ref, actual = (runs[k]["stream_audit"] for k in ("bf16", "profile"))
    failed = []
    if (
        ref["predicted"] != actual["predicted"]
        or ref["protected_passes"]
        or ref["fallback_count"]
    ):
        failed.append("inconsistent BF16 control")
    if actual["accepted_count"] == 0:
        failed.append("no candidate window used")
    dual = bool(config.get("reference_border") or config.get("protect_phase"))
    if actual["protected_passes"] != (actual["predicted"] if dual else 0):
        failed.append("protected BF16 pass count")
    adaptive = config.get("adaptive") is not None
    if adaptive:
        limit = config["max_retry"]
        check(0 <= limit <= 1, "invalid adaptive retry budget")
        if actual["fallback_fraction"] is None or actual["fallback_fraction"] > limit:
            failed.append("adaptive BF16 retry budget")
    elif actual["fallback_count"]:
        failed.append("unexpected BF16 retry")
    if config.get("overlap_power", 1) == 2 and (
        adaptive
        or any(r["accepted_count"] < 2 or r["overlap_edges"] < 1 for r in (ref, actual))
    ):
        failed.append("unverified non-air overlap")
    return failed


def _winding_pages(plan: Path) -> dict[str, str]:
    """Pin the native winding_pages::visit inputs without expanding large legacy plans."""
    if plan.stat().st_size > 16 << 20:
        # Only the native streaming legacy parser accepts plans of this size.
        return {}
    index = read(plan)
    if index.get("schema") != "winding-surface-scroll-paged-v1":
        return {}
    count, pages = index.get("count"), index.get("pages")
    width = 2048
    check(
        type(count) is int
        and 0 < count <= 1 << 20
        and "windows" not in index
        and isinstance(pages, list)
        and len(pages) == (count + width - 1) // width,
        "invalid winding page count",
    )
    files = {}
    for i, expected in enumerate(pages):
        page = plan.with_name(f"windows-{i}.json")
        check(
            not page.is_symlink()
            and page.is_file()
            and page.stat().st_size <= 16 << 20,
            "invalid winding page file",
        )
        payload = page.read_bytes()
        check(
            hashlib.sha256(payload).hexdigest() == expected,
            "invalid winding page checksum",
        )
        rows = json.loads(payload)
        check(
            isinstance(rows, list) and len(rows) == min(width, count - i * width),
            "invalid winding page length",
        )
        files[page.name] = expected
    return files


def profile_schema(scale):
    # Older production workers only accept v1 and ignore surface_input.
    # Make it impossible for them to silently apply raw calibration to scaled CT.
    if scale == "raw":
        return "sprezzatura-precision-v2"
    check(scale == "scaled", "unknown surface input")
    return "sprezzatura-precision-v1"


def _surface_input(metadata):
    # Legacy profiles always used scaled input, even if settings recorded
    # an unrelated ambient value for SPREZZATURA_NN_SURFACE_INPUT.
    if "surface_input" not in metadata:
        return "scaled"
    scale = metadata["surface_input"]
    check(
        scale in ("scaled", "raw")
        and metadata.get("settings", {}).get("SPREZZATURA_NN_SURFACE_INPUT", scale)
        == scale,
        "invalid or inconsistent profile surface input",
    )
    return scale


def replay(binary, worker, profile, plan, output):
    plan = plan.resolve(strict=True)
    binary, worker, profile = (
        p.resolve(strict=True) for p in (binary, worker, profile)
    )
    data, config = read(plan), read(profile)
    model, device = config["model"], config["device"]
    check(
        config["status"] == "validated" and config["layers"] and model in LIMITS,
        "a validated quantized profile is required",
    )
    scale = _surface_input(config)
    check(
        config["schema"] == profile_schema(scale)
        and (model == "winding" or scale == "scaled")
        and data.get("surface_input", scale) == scale,
        "invalid or conflicting surface input",
    )
    if "output_adapter" in config:
        check(
            _surface_input(config["output_adapter"]) == scale,
            "adapter surface input mismatch",
        )
    checkpoint, ct = [
        (plan.parent / data[key]).resolve(strict=True) for key in ("checkpoint", "ct")
    ]
    sources = {
        "binary": binary,
        "worker": worker,
        "profile": profile,
        "plan": plan,
        "ct": ct,
        "checkpoint": checkpoint,
    }
    stream = dict(data["stream"], ct=str(ct), batch=1)
    solve = model == "winding" or "recipe" in data
    step = 1.0
    if model == "qual":
        stream.update(
            schema="sprezzatura-fibres-v1",
            precision="bf16",
            window=config["side"],
            border=config["border"],
            tracer="ridge",
        )
    else:
        stream.update(schema="sprezzatura-winding-v1")
        sources["winding_plan"] = (plan.parent / data["winding_plan"]).resolve(
            strict=True
        )
    if solve:
        recipe = data["recipe"]
        step = float(recipe["sheet_step"])
        check(
            step > 0
            and math.isfinite(step)
            and recipe["surface"].get("flattening", "lscm") != "spiral",
            "need positive sheet_step and indexed UV export",
        )
    limits = dict(LIMITS[model])
    if solve:
        limits.update(LIMITS["winding"])
    check(not data.get("limits", {}).keys() - limits.keys(), "unknown replay limit")
    limits.update(data.get("limits", {}))
    check(
        all(math.isfinite(t) and t >= 0 for t in limits.values()),
        "invalid replay limit",
    )
    hashes = {k: digest(p) for k, p in sources.items()}
    check(hashes["checkpoint"] == config["checkpoint_sha256"], "checkpoint mismatch")
    staged = {}
    if model == "winding":
        index = sources["winding_plan"]
        pages = _winding_pages(index)
        for name, expected in pages.items():
            sources[name] = index.with_name(name)
            hashes[name] = expected
    output.mkdir(exist_ok=False)
    output = output.resolve()
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPREZZATURA_NN_")}
    env.update(
        SPREZZATURA_NN_PRECISION="bf16",
        SPREZZATURA_NN_LAYOUT="first",
        SPREZZATURA_NN_SURFACE_INPUT=scale,
    )
    for name in (
        "SPREZZATURA_NN_THREADS",
        "SPREZZATURA_NN_TF32",
        "SPREZZATURA_NN_ATTENTION_MIB",
    ):
        if name in config.get("settings", {}):
            env[name] = str(config["settings"][name])
    report = {
        "model": model,
        "device": device,
        "sha256": hashes,
        "limits": limits,
        "runs": {},
    }
    if model == "winding":
        report["surface_input"] = scale
    write(output / "inputs.json", report)
    exported = []
    for label in ("bf16", "profile"):
        root = output / label
        root.mkdir()
        expected = hashes["profile"] if label == "profile" else None
        if expected:
            env[PROFILE] = str(profile)
        run = report["runs"][label] = {"commands": []}

        def execute(command, *args, root=root, run=run):
            argv = [str(binary), command, *map(str, args)]
            run["commands"].append(argv)
            write(root / (command + ".argv.json"), argv)
            with (
                (root / (command + ".stdout")).open("xb") as out,
                (root / (command + ".stderr")).open("xb") as err,
            ):
                subprocess.run(
                    argv,
                    cwd=root,
                    env=dict(env),
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    check=True,
                    shell=False,
                )

        write(root / "stream.json", stream)
        folder = root / "stream"
        if model == "winding":
            winding = folder / "winding-surface"
            winding.mkdir(parents=True)
            for key in ("winding_plan", *pages):
                target = winding / ("PLAN.json" if key == "winding_plan" else key)
                shutil.copyfile(sources[key], target)
                check(
                    digest(target) == hashes[key],
                    "winding inputs changed during replay",
                )
                staged[target] = hashes[key]
        execute(
            "fibres" if model == "qual" else "winding",
            "--config",
            root / "stream.json",
            "--provider",
            worker,
            "--device",
            device,
            "--checkpoint",
            checkpoint,
            "--output",
            folder,
        )
        if model == "qual":
            receipt = folder / "fibres.json"
            identity = runtime = read(receipt)
            check(
                identity["status"] == "TRACED"
                and identity["windows"]["predicted"] > 0
                and identity["worker_exit"] == "clean",
                "empty or incomplete Qual stream",
            )
        else:
            receipt = winding / "winding_receipt.json"
            proof = read(receipt)
            identity = proof["identity"]
            runtime = identity["runtime"]["devices"][device]
            check(
                runtime.get("surface_input") == scale,
                f"{label} Winding surface input mismatch",
            )
            run["surface_input"] = runtime["surface_input"]
            manifest = winding / "winding_tiles.json"
            check(
                proof["manifest_sha256"] == digest(manifest)
                and identity["plan_sha256"] == hashes["winding_plan"]
                and identity["provider_sha256"] == hashes["worker"],
                "winding identity mismatch",
            )
        check(
            identity["checkpoint_sha256"] == hashes["checkpoint"]
            and runtime.get("precision_profile_sha256") == expected
            and runtime["precision"] == "bf16",
            "stream precision or checkpoint mismatch",
        )
        run["receipt_sha256"] = digest(receipt)
        run["stream_audit"] = stream_audit(
            root, model, identity, manifest if model == "winding" else None
        )
        if solve:
            resolved = dict(recipe, ct=str(ct))
            if model == "winding":
                resolved["winding_manifest"] = str(manifest)
            else:
                pairs = folder / "pairs.bin"
                check(
                    pairs.stat().st_size > 8,
                    "Qual solve needs nonempty pair constraints",
                )
                run["pairs_sha256"] = digest(pairs)
                resolved["fibres"] = dict(
                    recipe.get("fibres", {}),
                    fibre_pairs=str(pairs),
                    spacing_um=stream["spacing_xyz"],
                )
            write(root / "recipe.json", resolved)
            run["recipe_sha256"] = digest(root / "recipe.json")
            execute("run", "--config", root / "recipe.json", "--output", root / "run")
            execute("verify", "--output", root / "run")
        files = products(root, model, step, solve)
        run["products"] = {k: digest(path) for k, path in files.items()}
        exported.append(files)
    check(
        all(digest(path) == hashes[k] for k, path in sources.items())
        and all(digest(path) == expected for path, expected in staged.items()),
        "inputs changed during replay",
    )
    a, b = exported
    report["metrics"] = compare(a, b, recipe if solve else None)
    report["violations"] = violations(report["metrics"], limits)
    report["violations"].extend(stream_violations(config, report["runs"]))
    report["passed"] = not report["violations"]
    write(output / "comparison.json", report)
    if report["passed"] and solve:
        # Preserve the exact bytes identified in the native stream receipts.
        payload = profile.read_bytes()
        check(
            hashlib.sha256(payload).hexdigest() == hashes["profile"], "profile changed"
        )
        with (output / "deployment-profile.json").open("xb") as f:
            f.write(payload)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("binary", "worker", "profile", "plan", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    result = replay(**vars(parser.parse_args()))
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 2)
