"""Single-writer, resumable end-to-end orchestration."""

import fcntl
import itertools
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import signal
import shutil as shutil  # Preserve the planning hook for existing callers.
import sys
import time

import numpy as np

from . import __version__
from .config import (
    native_field_identity,
    tifxyz_settings,
)
from .io import Volume
from .util import atomic_json, digest, file_sha
from .workflow_products import (
    snapshot_exports as snapshot_exports,
    _validate_products as _validate_products,
    _tifxyz_ready as _tifxyz_ready,
)
from .workflow_stages import (
    stage_path as stage_path,
    STAGES as STAGES,
    RECEIPTS as RECEIPTS,
)
from .workflow_plan import _input_chunk_axes, plan_volume
from .workflow_request import validate_run


def stage_dependencies(stage, config):
    """Bind optional model and tracer code only to the stage that executes it."""
    if stage == "field" and config.get("field_kernel") == "native":
        return {"native_solver": native_field_identity(config)}
    if config.get("fibres"):
        return {}
    bounded = config.get("bounded_preparation")
    qual = config.get("prediction") == "qual-v2"
    names = []
    records = {}
    if stage == "prepare" and qual and not bounded:
        names.append("dynamic-network-architectures")
    if stage == "fibres" and (qual or bounded):
        if bounded and "WF_QUAL_LIBRARY" in os.environ:
            from .qual_native import configured

            records["native_qual"] = {"library_sha256": configured().sha256}
        else:
            names.extend(("avf-spline-generator", "numba"))
        if bounded:
            names.append("dynamic-network-architectures")
    for name in names:
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as error:
            extra = "models" if name == "dynamic-network-architectures" else "generation"
            raise ValueError(
                f"{stage} requires the installed {name} package. Install winding-field-cli[{extra}]"
            ) from error
        record = {"version": version}
        if name != "numba":
            spec = importlib.util.find_spec(name.replace("-", "_"))
            if not spec or not spec.submodule_search_locations:
                raise ValueError(f"{stage} cannot locate the installed {name} sources")
            root = Path(next(iter(spec.submodule_search_locations)))
            record["source_sha256"] = digest(
                {str(p.relative_to(root)): file_sha(p) for p in sorted(root.rglob("*.py"))}
            )
        records[name] = record
    return records


def implementation_sha():
    package = Path(__file__).parent
    files = {
        str(p.relative_to(package)): file_sha(p)
        for p in sorted(package.rglob("*"))
        if p.suffix in (".py", ".json", ".cu", ".cpp", ".cuh", ".hpp", ".h")
    }
    dependencies = {
        name: importlib.metadata.version(name)
        for name in ("torch", "numpy", "scipy", "winding-field")
    }
    core = importlib.metadata.distribution("winding-field")
    core_files = {}
    for name in sorted(core.read_text("top_level.txt").splitlines()):
        spec = importlib.util.find_spec(name)
        core_files[name] = file_sha(spec.origin)
        for location in spec.submodule_search_locations or ():
            root = Path(location)
            for source in sorted(root.rglob("*")):
                if (
                    source.suffix in (".py", ".cu", ".cpp", ".cuh", ".hpp", ".h", ".lean", ".json")
                    or source.name == "lean-toolchain"
                ):
                    core_files[f"{name}/{source.relative_to(root)}"] = file_sha(source)
    files["winding-field"] = core_files
    return digest(dict(files=files, dependencies=dependencies))


def open_volume(config):
    local = config.get("local")
    if not local and str(config["source"]).startswith(("http", "s3://")):
        name = str(config["source"]).rstrip("/").rsplit("/", 1)[-1]
        for base in os.environ.get("WINDING_CT_ROOTS", "./data:~/data:/data:/workspace/ct").split(
            os.pathsep
        ):
            path = Path(base).expanduser() / name
            if path.is_dir():
                local = str(path)
                break
    return Volume(
        config["source"],
        local=local,
        cache=config.get("cache"),
        cache_bytes=config.get("cache_bytes", 2 << 30),
        offline=config.get("offline", False),
        # Resume and reuse re-check every ledger-pinned chunk; cached bytes that match the
        # ledger need no S3 round trip (4,368 sequential requests took 20-35 min on 175A).
        trust_ledger=True,
        voxel_um=config.get("voxel_um"),
        level=config.get("level", 0),
        decoded_cache_bytes=(
            config.get("_import_cache_bytes", 256 << 20) // 6
            if config.get("lasagna_input")
            and not str(config["source"]).startswith(("http", "s3://"))
            else 0
        ),
        reserve_bytes=config.get("reserve_bytes", 1 << 30),
    )


def plan(config, volume=None, stages=()):
    return plan_volume(config, volume, stages, open_volume=open_volume)


def _check_native_resume(root, state, config, until, target, device):
    """Check the pinned solver under the run lock before changing published state."""
    if config.get("field_kernel") != "native":
        return
    from field_store import checkpoint_snapshot, effective_budget

    field = root / "field"
    if "field" in state["stages"]:
        if target is None or target <= effective_budget(field, config.get("sweeps", 4)):
            return  # Consuming a closed field does not require the native library.
    elif until in ("prepare", "fibres") and target is None:
        return
    if device is not None:
        config = dict(config, device=device)
    dependencies = stage_dependencies("field", config)
    recorded = state.get("stage_dependencies", {}).get("field")
    if recorded is not None and dependencies != recorded:
        raise ValueError("field dependencies changed. Restore the original environment.")
    if (field / "CHECKPOINT.json").exists():
        identity = checkpoint_snapshot(field).manifest["identity"]
        if (
            identity.get("kernel") != "native"
            or identity.get("native_solver") != dependencies["native_solver"]
        ):
            raise ValueError("native field solver differs from the checkpoint")


def _move_device(root, state, config, device):
    """Change the saved device of a run whose field has not started (CPU prepare, GPU field).

    The device enters the field checkpoint identity, so it can change only while no field
    exists; the completed stages before the field are device independent and stay verified
    by their hashes. Bounded preparation runs inference in its stages and is refused.
    """
    import torch

    if config.get("bounded_preparation"):
        raise ValueError("device override is not available for bounded preparation runs")
    missing = [s for s in ("prepare", "fibres") if s not in state["stages"]]
    if missing:
        raise ValueError(
            "device override requires completed prepare and fibres stages; missing "
            + ", ".join(missing)
        )
    if "field" in state["stages"] or (root / "field").exists():
        raise ValueError(
            "device override is refused once the field has started: the device is part of "
            "the field checkpoint identity; use a new output with --reuse-from"
        )
    try:
        torch.empty(0, device=device)  # Fail here, before RUN.json changes, if it is unusable.
    except Exception as error:  # CPU-only torch raises AssertionError for CUDA devices.
        raise ValueError(f"device {device} is not usable on this host: {error}") from None
    state.setdefault("device_changes", []).append(
        {"from": config.get("device"), "to": device, "at": time.time()}
    )
    config = dict(config, device=device)
    state["config"] = config
    atomic_json(root / "RUN.json", state)
    print(f"[resume] device {state['device_changes'][-1]['from']} -> {device}", file=sys.stderr)
    return config


def run(
    config,
    resume=False,
    until=None,
    extra_surface_seconds=0,
    field_sweeps=None,
    offline=False,
    device=None,
    execution=None,
):
    from .input_settings import check_recipe_sources

    path, terminal, until, native_until = validate_run(
        config,
        resume,
        until,
        extra_surface_seconds,
        field_sweeps,
        offline,
        device,
        execution,
    )
    config = dict(config)
    output = Path(config["output"]).expanduser()
    if not resume and output.is_symlink():
        raise FileExistsError("output is a symlink; use a new directory")
    root = output.resolve()
    config["output"] = str(root)
    if root.exists() and not resume:
        raise FileExistsError("output exists; use resume or a new directory")
    if resume and not (root / "RUN.json").is_file():
        raise FileNotFoundError("resume requires an existing output with RUN.json")
    root.mkdir(parents=True, exist_ok=resume)
    with (root / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            state = json.loads((root / "RUN.json").read_bytes())
            if state["config"] != config:
                raise ValueError("run configuration changed; use a new output")
            if config.get("reuse_from") and not state.get("reuse"):
                raise ValueError("reuse admission incomplete; use a new output")
            _check_native_resume(root, state, config, until, field_sweeps, device)
            if execution:
                from . import execution as settings

                pending = [name for name, _ in path if name not in state["stages"]]
                before = config
                config = settings.apply(state, config, execution, pending)
                if config is not before:
                    atomic_json(root / "RUN.json", state)
                    for key, change in state["execution_changes"][-1]["changes"].items():
                        print(
                            f"[resume] {key} {change['from']!r} -> {change['to']!r}",
                            file=sys.stderr,
                        )
            if device is not None and device != config.get("device"):
                config = _move_device(root, state, config, device)
            if state.get("implementation_sha256") != implementation_sha():
                if "compat" not in state:
                    raise ValueError(
                        "implementation changed; resume with the original package (v1.5.0 for pre-cutover runs) or use a new output"
                    )
                # Newer code continues the stages it computes identically (compat.py);
                # completed stages are verified by their output hashes below.
                from . import compat

                pending = [name for name, _ in path if name not in state["stages"]]
                if field_sweeps is not None and "field" not in pending:
                    pending.append("field")
                problems = compat.incompatibilities(state["compat"], pending)
                if problems:
                    raise ValueError(
                        "this version cannot continue the run ("
                        + "; ".join(problems)
                        + "); resume with the original package or use a new output"
                    )
                state.setdefault("continued_with", []).append(
                    dict(
                        version=__version__,
                        implementation_sha256=implementation_sha(),
                        stages=pending,
                        at=time.time(),
                    )
                )
            from .ct_reader import runtime_identity

            if "source" in state and state["source"].get("native_runtime") != runtime_identity():
                raise ValueError("CT native runtime changed; resume with the original runtime")
            if field_sweeps is not None:
                from .field_budget import effective_budget, ensure_reopenable

                if not (root / "field/CHECKPOINT.json").is_file():
                    raise ValueError("field sweep extension requires an existing checkpoint")
                budget = effective_budget(root / "field", config.get("sweeps", 4))
                if field_sweeps < budget:
                    raise ValueError("field sweep target cannot decrease")
                published = "field" in state["stages"] or (root / "FIELD.json").exists()
                if published and config.get("bounded_preparation"):
                    # Bounded publication is gated on global verification.
                    raise ValueError("cannot extend a published bounded field")
                if published and field_sweeps > budget:
                    stages = [name for name, _ in path]
                    later = [
                        name
                        for name in stages[stages.index("field") + 1 :]
                        if name in state["stages"]
                    ]
                    if later:
                        raise ValueError(
                            "field has later stages (" + ", ".join(later) + "); use a new output"
                        )
                    ensure_reopenable(root)
                    # Reopen the ordinary field stage; field.solve archives the published
                    # FIELD.json and continues the checkpoint from its last sweep.
                    state["stages"].pop("field", None)
                    state.setdefault("field_extensions", []).append(
                        dict(from_sweeps=budget, to_sweeps=field_sweeps, at=time.time())
                    )
                    atomic_json(root / "RUN.json", state)
            (root / "STOP").unlink(missing_ok=True)
        else:
            state = dict(
                schema="winding-field-run-v1",
                version=__version__,
                config=config,
                stages={},
                preparation_only=bool(
                    config.get("bounded_preparation") and config.get("fibres") and until == "fibres"
                ),
                status="STARTING",
                physical_acceptance=False,
                created=time.time(),
            )
            if terminal == "tifxyz":
                state.update(
                    experimental=True,
                    comparison_status="UNMEASURED",
                    comparison_reason="reference OOM",
                    native_face_identity=False,
                    native_topology_equivalence="UNMEASURED",
                )
            atomic_json(root / "RUN.json", state)
        if offline:
            config = dict(config, offline=True)
        interrupted = False

        def handle(signum, frame):
            nonlocal interrupted
            interrupted = True

        previous = {sig: signal.signal(sig, handle) for sig in (signal.SIGINT, signal.SIGTERM)}
        stop = lambda: interrupted or (root / "STOP").exists()

        def unfinished(result):
            if result.get("status") not in ("PAUSED", "BLOCKED", "FAILED"):
                raise ValueError("unexpected tifxyz worker result")
            state.update(status=result["status"], tifxyz_result=result, updated=time.time())
            atomic_json(root / "RUN.json", state)
            return state

        volume = None
        fibres_input = None
        try:
            if not resume:
                from . import compat

                state["implementation_sha256"] = implementation_sha()
                state["compat"] = compat.record()
            import torch
            from .predict import prepare
            from .fibres import trace
            from .field import solve
            from .meshes import mesh
            from .flattening.legacy_charts import flatten
            from .exports import export_lasagna, export_afv

            torch.set_num_threads(config.get("threads", min(4, os.cpu_count() or 1)))
            volume = open_volume(config)
            if "source" in state and state["source"] != volume.identity:
                raise ValueError("source metadata changed")
            state["source"] = volume.identity
            if config.get("fibres"):
                from .afv import source_identity

                fibres_input = source_identity(
                    config["fibres"], config.get("fibres_geometry"), volume.identity
                )
                if "fibres_input" in state and state["fibres_input"] != fibres_input:
                    raise ValueError("external AFV input identity changed")
                state["fibres_input"] = fibres_input
            if not resume and config.get("reuse_from"):
                from .reuse import reuse_stages

                try:
                    reused = reuse_stages(
                        Path(config["reuse_from"]),
                        root,
                        config,
                        volume,
                        config.get("reuse_from_sha256"),
                        stop,
                    )
                except InterruptedError:
                    state["status"] = "PAUSED"
                    atomic_json(root / "RUN.json", state)
                    return state
                state.update(reused)
                atomic_json(root / "RUN.json", state)
                print("[prepare/fibres] reused verified stages", file=sys.stderr, flush=True)
            else:
                volume.bind_ledger(
                    root / "source.sqlite",
                    quota_bytes=config.get("bounded_bytes", 12 << 30) // 64
                    if config.get("bounded_preparation") and config.get("fibres")
                    else None,
                )
            if resume:
                volume.validate_used()
                result = _validate_products(
                    root, dict(state, config=config), stop, volume, verified_fibres=fibres_input
                )
                if result is not None:
                    if terminal == "surfaces":
                        state["native_result"] = result
                        if result["status"] not in ("COMPLETE", "PARTIAL"):
                            state.update(status=result["status"], updated=time.time())
                            atomic_json(root / "RUN.json", state)
                            return state
                    else:
                        if result["status"] not in ("TIFXYZ_VERIFIED", "TIFXYZ_PARTIAL_VERIFIED"):
                            return unfinished(result)
                        state["tifxyz_result"] = result
            estimate = plan(config, volume, state["stages"])
            state["plan"] = estimate
            from .config import effective_surface_model

            surface_kind = effective_surface_model(config)
            if (
                not resume
                and surface_kind == "lasagna"
                and not config.get("lasagna_input")
                and (config.get("fibres") or config.get("prediction", "classical") != "classical")
            ):
                from . import lasagna

                lasagna.runtime_identity(config.get("lasagna_python"))
                lasagna.checkpoint(
                    config.get("lasagna_model_path"),
                    config.get("offline", False),
                    prediction="lasagna",
                )
            if not resume and surface_kind == "winding-surface" and not config.get("winding_tiles"):
                from . import models

                models.checkpoint(
                    config.get("winding_model_path"),
                    config.get("offline", False),
                    prediction="winding-surface",
                )
            if estimate["lasagna_input"]:
                if "lasagna_input" in state and state["lasagna_input"] != estimate["lasagna_input"]:
                    raise ValueError("external Lasagna input identity changed")
                state["lasagna_input"] = estimate["lasagna_input"]
            if estimate.get("winding_tiles_input"):
                if (
                    "winding_tiles_input" in state
                    and state["winding_tiles_input"] != estimate["winding_tiles_input"]
                ):
                    raise ValueError("external winding tiles input identity changed")
                state["winding_tiles_input"] = estimate["winding_tiles_input"]
            reserve = max(estimate["reserve_bytes"], estimate.get("tifxyz_reserve_disk_bytes", 0))
            # The estimate assumes uncompressed products; a measured ratio may scale it.
            required = int(
                estimate["estimated_remaining_bytes"] * config.get("disk_estimate_fraction", 1.0)
            )
            if terminal not in state["stages"] and estimate["free_bytes"] < required + reserve:
                if terminal == "tifxyz":
                    return unfinished(
                        dict(
                            status="BLOCKED",
                            reasons=[
                                dict(code="DISK_HEADROOM", detail="planned products and reserve")
                            ],
                        )
                    )
                raise OSError(
                    "insufficient disk space for products and reserve; choose explicit stride/ROI or another disk"
                )
            if estimate["ct_policy"] == "download" and not state["stages"]:
                low = np.array(estimate["input_lo_zyx"])
                high = np.array(estimate["input_hi_zyx"])
                chunks = np.array(volume.chunks)
                for key in itertools.product(*_input_chunk_axes(config, low, high, chunks)):
                    a = np.array(key) * chunks
                    b = np.minimum(a + chunks, volume.shape)
                    volume.read(a, b)
                    if stop():
                        state["status"] = "PAUSED"
                        atomic_json(root / "RUN.json", state)
                        return state
            for stage, receipt in path:
                if stage not in state["stages"]:
                    dependencies = stage_dependencies(stage, config)
                    recorded = state.setdefault("stage_dependencies", {})
                    if stage in recorded and recorded[stage] != dependencies:
                        raise ValueError(
                            f"{stage} dependencies changed. Restore the original environment."
                        )
                    recorded[stage] = dependencies
                    state.update(status="RUNNING", active_stage=stage, updated=time.time())
                    atomic_json(root / "RUN.json", state)
                    print(f"[{stage}] started", file=sys.stderr, flush=True)
                    started = time.monotonic()
                    if stage == "prepare":
                        if config.get("bounded_preparation"):
                            from .bounded_pipeline import prepare as bounded_prepare

                            result = bounded_prepare(volume, root, config, stop)
                        else:
                            imported = estimate["lasagna_input"]
                            verified = imported if imported and "path" in imported else None
                            imported_winding = estimate.get("winding_tiles_input")
                            verified_winding = (
                                imported_winding
                                if imported_winding and "manifest_path" in imported_winding
                                else None
                            )
                            result = prepare(
                                volume,
                                root,
                                config,
                                stop,
                                verified_lasagna=verified,
                                verified_winding=verified_winding,
                            )
                        if result["status"] == "PREPARED" and not config.get("bounded_preparation"):
                            if (
                                export_lasagna(
                                    root,
                                    stop,
                                    workers=config.get("import_workers", 1),
                                    reserve_bytes=config.get("reserve_bytes", 0),
                                )
                                is None
                            ):
                                result = dict(status="PAUSED")
                    elif stage == "fibres":
                        if config.get("bounded_preparation"):
                            from .bounded_pipeline import fibres as bounded_fibres

                            result = bounded_fibres(volume, root, config, stop)
                        else:
                            result = trace(root, config, stop, verified_source=fibres_input)
                        if result["status"] == "FIBRES_READY":
                            sha = export_afv(
                                root,
                                stop,
                                quota_bytes=config.get("bounded_bytes", 12 << 30) // 8
                                if config.get("bounded_preparation")
                                else None,
                            )
                            if sha is None:
                                result = dict(status="PAUSED")
                            else:
                                result["afv_sha256"] = sha
                                atomic_json(root / receipt, result)
                    elif stage == "field":
                        result = solve(
                            root,
                            config,
                            stop,
                            **({"sweep_target": field_sweeps} if field_sweeps is not None else {}),
                        )
                    elif stage == "mesh":
                        result = mesh(root, config, stop)
                    elif stage == "original":
                        from .flattening.original_pipeline import run_original

                        result = run_original(root, config, volume, stop)
                    elif stage == "tifxyz":
                        from .tifxyz import export_field

                        out = root / "tifxyz"
                        continuing = out.exists()
                        settings = tifxyz_settings(out, config["tifxyz_request"], resume=continuing)
                        result = export_field(root, out, settings, resume=continuing, stop=stop)
                        if result.get("status") not in ("READY", "PARTIAL"):
                            return unfinished(result)
                        marker_sha = _tifxyz_ready(
                            out,
                            result,
                            config["tifxyz_request_sha256"],
                            config["tifxyz_request"].get("coverage_policy", "strict"),
                        )
                        state["tifxyz_result"] = result
                    elif stage == "surfaces":
                        from .native_pipeline import run_native

                        result = run_native(
                            root, config, stop, native_until, extra_seconds=extra_surface_seconds
                        )
                        state["native_result"] = result
                        if result.get("status") not in ("COMPLETE", "PARTIAL"):
                            state.update(status=result.get("status", "FAILED"), updated=time.time())
                            atomic_json(root / "RUN.json", state)
                            return state
                    else:
                        result = flatten(
                            root, config, volume if config.get("previews", True) else None, stop
                        )
                    if result["status"] == "PAUSED":
                        state["status"] = "PAUSED"
                        atomic_json(root / "RUN.json", state)
                        return state
                    snapshot_exports(root, stage)
                    state["stages"][stage] = dict(
                        receipt=receipt,
                        sha256=file_sha(root / receipt),
                        seconds=time.monotonic() - started,
                    )
                    if stage == "tifxyz":
                        state["stages"][stage].update(
                            status=result["status"],
                            coverage_complete=result["coverage_complete"],
                            **{result["status"].lower() + "_sha256": marker_sha},
                        )
                    state["io"] = volume.stats()
                    atomic_json(root / "RUN.json", state)
                    print(
                        f"[{stage}] ready ({state['stages'][stage]['seconds']:.2f}s)",
                        file=sys.stderr,
                        flush=True,
                    )
                if stage == until:
                    break
            check_recipe_sources(config)
            if config.get("fibres") and fibres_input != source_identity(
                config["fibres"], config.get("fibres_geometry"), volume.identity
            ):
                raise ValueError("external AFV input changed during run")
            if config.get("winding_tiles"):
                from . import winding_surface

                if winding_surface.source_identity(
                    config["winding_tiles"], volume.identity, estimate["observations"]
                ) != estimate.get("winding_tiles_input"):
                    raise ValueError("external winding tiles changed during run")
            state.update(
                status="COMPLETE" if terminal in state["stages"] else "PAUSED",
                updated=time.time(),
                io=volume.stats(),
            )
            if terminal == "tifxyz" and terminal in state["stages"]:
                state["coverage_complete"] = state["stages"][terminal]["coverage_complete"]
                if not state["coverage_complete"]:
                    state["status"] = "PARTIAL"
            if terminal == "surfaces" and terminal in state["stages"]:
                state["status"] = json.loads((root / "SURFACES.json").read_bytes())["status"]
            atomic_json(root / "RUN.json", state)
            if state["status"] == "COMPLETE" and terminal == "flatten":
                from .demo import gallery

                gallery(root)
            return state
        except Exception as error:
            state.update(status="FAILED", error=str(error), updated=time.time())
            atomic_json(root / "RUN.json", state)
            raise
        finally:
            if volume is not None:
                volume.close()
            if (
                config.get("bounded_preparation")
                and config.get("fibres")
                and not state.get("reuse")
                and state.get("status") in ("PAUSED", "COMPLETE")
                and set(state.get("stages", {})) == {"prepare", "fibres"}
            ):
                from .reuse import seal_prepared_asset

                state["prepared_asset_sha256"] = seal_prepared_asset(root)
                atomic_json(root / "RUN.json", state)
            for sig, handler in previous.items():
                signal.signal(sig, handler)
