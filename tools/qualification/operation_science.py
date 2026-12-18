"""Exercise installed CPU operation entry points on generated scientific inputs.

Use the science Python with -I -B. The checkout supplies fixture generators
only. No application implementation is imported from the test directory.
"""

import argparse
import csv
import hashlib
import io
import json
import multiprocessing
import os
import runpy
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing, contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MATRIX = ROOT / "records/compatibility.csv"
CLI = ROOT / "components/cli"
BASE_MATRIX = ROOT / "records/compatibility-59.csv"
BASE_SHA = "fdab3b526bc74b0ae0f474ea18de45bf2c5b4d1bc1627d59896f2fdb97e00a92"
SURFACE = "scroll surface"
EXTENSION = {SURFACE: "wf.scroll_surface"}
INTERMEDIATE = {
    **dict.fromkeys(
        ("run", "prepare", "fibres", "field", "mesh", "flatten", "assemble"),
        "PAUSED",
    ),
    "constant-sheet status": "RUNNING",
    "prepared build": "SWEEP_BUDGET_REACHED",
    "prepared resume": "SWEEP_BUDGET_REACHED",
}


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False))
    return path


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def directory(path):
    path.mkdir()
    return path


EXTERNAL = {
    "models",
    "constant-sheet flatten",
    "constant-sheet import-native",
    "surface-geometry-check",
}


def matrix():
    archived = BASE_MATRIX.read_bytes()
    if hashlib.sha256(archived).hexdigest() != BASE_SHA:
        raise ValueError("Changed historical operation matrix")
    rows = list(csv.DictReader(io.StringIO(archived.decode("utf-8"))))
    routes = {row["host_path"]: row["operation_id"] for row in rows}
    if (
        len(routes) != 59
        or len(rows) != 59
        or len(set(routes.values())) != 59
        or not all(routes)
        or not all(routes.values())
    ):
        raise ValueError("Unexpected operation matrix")
    with MATRIX.open() as f:
        active = list(csv.DictReader(f))
    if (
        len(active) != 60
        or {row["host_path"]: row["operation_id"] for row in active}
        != routes | EXTENSION
    ):
        raise ValueError("Unexpected candidate operation matrix")
    return routes


def failure_cause(exc, *, stdout="", stderr="", diagnostic=None):
    """Report a known rejection category without copying paths from private logs."""
    try:
        result = json.loads(stdout)
    except (ValueError, RecursionError):
        result = None
    if isinstance(result, dict) and result.get("status") == "BLOCKED":
        blocked = result.get("tifxyz_result", result)
        reasons = blocked.get("reasons") if isinstance(blocked, dict) else None
        if isinstance(reasons, list) and reasons and isinstance(reasons[0], dict):
            code = reasons[0].get("code")
            if code in (
                "RAM_HEADROOM",
                "DISK_HEADROOM",
                "MEMORY_BUDGET",
                "SCRATCH_BUDGET",
                "RSS_OBSERVATION",
                "CPU_AFFINITY",
                "WORKER_RESOURCE_EXIT",
            ):
                return code
    details = [str(exc), stderr]
    if diagnostic is not None:
        try:
            receipt = read(diagnostic)
        except (OSError, ValueError, RecursionError):
            receipt = None
        if isinstance(receipt, dict) and isinstance(receipt.get("error"), str):
            details.append(receipt["error"])
    for message, code in (
        ("under effective memory limits", "MEMORY_ADMISSION"),
        ("native process-tree RSS cap exceeded", "MEMORY_BUDGET"),
        ("disk reserve", "DISK_HEADROOM"),
        ("insufficient space for batch", "DISK_HEADROOM"),
        ("MemorySwapMax", "CGROUP_LIMITS"),
        ("regular atlas payload required: PREPARED.json", "PREPARED_MISSING"),
        ("Flatboi binary SHA256 mismatch", "FLATBOI_BINARY_PIN"),
        ("Flatboi launcher SHA256 mismatch", "FLATBOI_LAUNCHER_PIN"),
        ("Flatboi launcher is not executable", "FLATBOI_LAUNCHER_MODE"),
        ("unknown checkpoint recipe", "CHECKPOINT_RECIPE"),
        ("checkpoint launcher required", "CHECKPOINT_LAUNCHER"),
        ("Helena tool hash mismatch", "HELENA_TOOL_PIN"),
        ("incomplete Helena inputs", "HELENA_INPUTS"),
        ("native exit ", "NATIVE_EXIT"),
        ("No such file or directory", "FILE_MISSING"),
    ):
        if any(message in detail for detail in details):
            return code
    return None


class Replay:
    def __init__(self):
        self.routes = matrix()
        self.rows = {
            name: {"operation_id": op, "host_path": name, "status": "NOT_RUN"}
            for name, op in self.routes.items()
        }
        self.extension = {
            "operation_id": EXTENSION[SURFACE],
            "host_path": SURFACE,
            "status": "NOT_RUN",
        }
        self.errors = []
        self.identity = {}
        self.groups = {}
        self.workspace = None

    @contextmanager
    def run(self, name, *args, evidence=None, diagnostic=None):
        from winding_field.cli import main

        row = self.extension if name == SURFACE else self.rows[name]
        if row["status"] != "NOT_RUN":
            raise ValueError("duplicate operation")
        row.update(status="FAIL", reason="dispatch or product assertion failed")
        if evidence:
            row["evidence"] = evidence.copy()
        before = fingerprints(self.workspace) if self.workspace else None
        out, err = io.StringIO(), io.StringIO()
        argv = list(map(str, args))
        if name in {"surface-probe", "surface-atlas"}:
            row["backend"] = "C++ SLIM test adapter"
            row["backend_sha256"] = sha(Path(os.environ["SPREZZATURA_SURFACE_APP"]))
        try:
            with redirect_stdout(out), redirect_stderr(err):
                if name == "winding_field.tifxyz_build":
                    from winding_field.tifxyz_build import main as build

                    code = build(argv)
                elif name in {
                    "winding_field.flattening.patch_continue",
                    "tifxyz",
                    "verify-tifxyz",
                }:
                    # TIFXYZ admits memory using the controller's RSS. Give
                    # each command a fresh controller without loaded models.
                    entry = (
                        [name]
                        if name.startswith("winding_field.")
                        else ["winding_field", name]
                    )
                    p = subprocess.run(
                        [sys.executable, "-I", "-B", "-m", *entry, *argv],
                        check=False,
                        capture_output=True,
                        text=True,
                    )
                    out.write(p.stdout)
                    err.write(p.stderr)
                    code = p.returncode
                else:
                    code = main([*name.split(), *argv])
            if type(code) is not int:
                raise TypeError("expected an integer exit status")
            row["exit_code"] = code
            if code != 0:
                row["reason"] = f"entry point returned {code}"
                raise RuntimeError(f"{name}: {code}")
        except (SystemExit, Exception) as exc:
            if "exit_code" not in row:
                row["reason"] = f"entry point raised {type(exc).__name__}"
            if isinstance(exc, SystemExit):
                row["exit_code"] = exc.code if type(exc.code) is int else 1
            for label, log in (("stdout", out), ("stderr", err)):
                row[label + "_sha256"] = hashlib.sha256(
                    log.getvalue().encode()
                ).hexdigest()
            if cause := failure_cause(
                exc, stdout=out.getvalue(), stderr=err.getvalue(), diagnostic=diagnostic
            ):
                row["cause"] = cause
            raise
        content = out.getvalue()
        row["stdout_sha256"] = hashlib.sha256(content.encode()).hexdigest()
        try:
            result = json.loads(content)
        except ValueError:
            result = content.strip()
        try:
            if name == SURFACE and isinstance(result, str):
                # The CPU CLI prints one JSON line per progress event before READY.
                *progress, result = map(json.loads, content.splitlines())
                if not progress or any(
                    item.get("shard") != 0
                    or item.get("of") != 2
                    or item.get("air") != 0
                    or item.get("windows") not in (1, 2)
                    or "status" in item
                    for item in progress
                ):
                    raise ValueError("unexpected scroll inference progress")
            yield result
            if self.workspace:
                row["product"] = observe_product(name, self.workspace, before, result)
        except (SystemExit, Exception) as exc:
            row["reason"] = f"product check raised {type(exc).__name__}"
            if cause := failure_cause(exc):
                row["cause"] = cause
            raise
        if isinstance(result, dict):
            for key in (
                "status",
                "skipped",
                "fallback",
                "global_converged",
                "observed_nodes",
                "relative_residual",
                "rays",
                "pieces_with_geometry",
                "admissible_chunks",
                "supported_tiles",
                "DONE",
                "saved",
                "calculated",
                "energy",
            ):
                if key in result and isinstance(result[key], (str, int, float)):
                    row.setdefault("observed", {})[key] = result[key]
        if evidence:
            row["evidence"] = evidence.copy()
        if self.workspace:
            validate_observation(row)
        row.pop("reason")
        row.update(status="PASS")
        print("PASS", name, flush=True)

    def exercise(self, group, root):
        self.workspace = root / group.__name__
        try:
            group(self.run, directory(self.workspace))
        except (SystemExit, Exception) as exc:  # noqa: BLE001 - record failures and continue independent groups
            self.record_error(group.__name__, exc)
        finally:
            self.workspace = None

    def record_error(self, group, exc):
        error = {"group": group, "error": type(exc).__name__}
        if cause := failure_cause(exc):
            error["cause"] = cause
        self.errors.append(error)
        print("FAIL", group, type(exc).__name__, cause or "", file=sys.stderr)

    def report(self, profile, blocked):
        rows = []
        for name, item in self.rows.items():
            row = item.copy()
            if row["status"] == "NOT_RUN":
                if name in blocked:
                    row.update(status="BLOCKED", reason=blocked[name])
                else:
                    row.update(
                        reason="No dispatch. Inspect the preceding group or setup failure."
                    )
            rows.append(row)
        counts = {
            k: sum(r["status"] == k for r in rows)
            for k in ("PASS", "FAIL", "BLOCKED", "NOT_RUN")
        }
        ok = not self.errors and counts["PASS"] == len(rows)
        if (
            profile == "cpu"
            and not self.errors
            and not counts["FAIL"]
            and not counts["NOT_RUN"]
        ):
            ok = all(
                row["status"] == "PASS" or row["host_path"] in EXTERNAL for row in rows
            )
        extension = self.extension.copy()
        if extension["status"] == "NOT_RUN" and SURFACE in blocked:
            extension.update(status="BLOCKED", reason=blocked[SURFACE])
        elif extension["status"] == "NOT_RUN":
            extension["reason"] = (
                "No dispatch. Inspect the preceding group or setup failure."
            )
        # The CPU profile excludes absent model files only. A supplied model is mandatory.
        ok = ok and (
            extension["status"] == "PASS"
            or (profile == "cpu" and extension["status"] == "BLOCKED")
        )
        return {
            "schema": "sprezzatura-host-operation-products-2",
            "extensions": [extension],
            "base_matrix_sha256": sha(BASE_MATRIX),
            "qualified": False,
            "delivery_verified": False,
            "matrix_sha256": sha(MATRIX),
            "runner_sha256": sha(Path(__file__)),
            "profile": profile,
            "profile_checks_passed": ok,
            "counts": counts,
            "errors": self.errors,
            "operations": rows,
            "identity": self.identity,
            "observation_counts": {
                kind: sum(r.get("product", {}).get("kind") == kind for r in rows)
                for kind in ("CHECKPOINT", "FILE_CHANGE", "RESPONSE")
            },
            **({"isolated_groups": self.groups} if self.groups else {}),
        }


def installed():
    from importlib.metadata import version

    import field_store
    import winding_field

    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("Use -I without disabling assertions")
    identity = {
        "python": sys.version.split()[0],
        "versions": {
            name: version(name)
            for name in (
                "winding-field",
                "winding-field-cli",
                "numpy",
                "scipy",
                "torch",
                "matplotlib",
                "libigl",
                "Pillow",
                "tifffile",
            )
        },
    }
    for name, module, source in (
        ("cli", winding_field, CLI / "src/winding_field"),
        ("core", field_store, ROOT / "components/core/src"),
    ):
        package = Path(module.__file__).resolve().parent
        if package.is_relative_to(ROOT):
            raise RuntimeError("Use installed Core and CLI wheels")
        hashes = {}
        if name == "core":
            runpy.run_path(str(ROOT / "tools/repo/sources.py"))[
                "export_core_reference"
            ](source.parent)
        for f in sorted(source.rglob("*.py")):
            key = f.relative_to(source)
            hashes[str(key)] = sha(f)
            if hashes[str(key)] != sha(package / key):
                raise RuntimeError(f"Installed {name} differs at {key}")
        identity[name + "_python_sha256"] = hashlib.sha256(
            json.dumps(hashes, sort_keys=True).encode()
        ).hexdigest()
    fixture_hashes = {p.name: sha(p) for p in (CLI / "tests").glob("*.py")}
    identity["fixtures_sha256"] = hashlib.sha256(
        json.dumps(fixture_hashes, sort_keys=True).encode()
    ).hexdigest()
    identity["research_sha256"] = sha(Path(__file__).with_name("operation_research.py"))
    sys.path.append(str(CLI / "tests"))
    return identity


def diagnostics(run, d):
    with run("doctor", "--prediction", "classical") as r:
        assert r["preflight"]["ready"] and r["reader"].startswith("vc_reader-")
    with run(
        "run-watch",
        "--output",
        d / "watch",
        "--reserve-gib",
        0,
        "--",
        sys.executable,
        "-I",
        "-B",
        "-m",
        "winding_field",
        "doctor",
        "--prediction",
        "classical",
    ) as r:
        assert (
            r["state"] == "completed"
            and read(d / "watch/stdout.log")["preflight"]["ready"]
        )


def verified_file(folder, name, record):
    """Reopen one manifest member, including the byte count and digest."""
    path = folder / name
    if (
        Path(name).name != name
        or path.resolve(strict=True) != path
        or not path.is_file()
        or type(record["bytes"]) is not int
        or path.stat().st_size != record["bytes"]
        or not record["bytes"]
        or sha(path) != record["sha256"]
    ):
        raise ValueError("invalid product file")
    return record["sha256"]


def field_chunks(folder):
    chunks = read(folder / "CHECKPOINT.json")["chunks"]
    if not chunks or len({item["path"] for item in chunks.values()}) != len(chunks):
        raise ValueError("missing or duplicate field chunks")
    return {
        key: verified_file(folder, item["path"], item) for key, item in chunks.items()
    }


def rendered_products(root):
    """Measure published pixels and coordinates independently of the CLI status."""
    import numpy as np
    from PIL import Image

    files = {}
    observed = 0
    xyz = 0
    partial = 0
    for level in read(root / "SURFACES.json")["levels"]:
        for component in level["components"]:
            relative = Path(level["path"]) / component["path"]
            folder = root / "surfaces" / relative
            if (
                len(relative.parts) != 2
                or not relative.parts[0].startswith("level-")
                or not relative.parts[1].startswith("component-")
                or folder.resolve(strict=True) != folder
                or str(relative / "mask.png") in files
            ):
                raise ValueError("invalid rendered component")
            with (
                Image.open(folder / "mask.png") as mask,
                Image.open(folder / "sheet.png") as sheet,
            ):
                pixels = np.asarray(mask)
                alpha = np.asarray(sheet.getchannel("A"))
            counts = {
                key: int(np.count_nonzero(pixels == value))
                for value, key in enumerate(
                    ("background", "unsupported_ct", "observed_ct", "ambiguous_xyz")
                )
            }
            if (
                list(pixels.shape) != component["grid"]["shape_yx"]
                or sum(counts.values()) != pixels.size
                or counts != component["counts"]
                or not np.array_equal(alpha, (pixels == 2) * 255)
            ):
                raise ValueError("render mask and observations disagree")
            observed += counts["observed_ct"]
            for name in ("mask.png", "sheet.png"):
                files[str(relative / name)] = sha(folder / name)
            publication = read(folder / "TIFXYZ.json")
            if (
                read(folder / "RENDER.json") | {"tifxyz": publication} != component
                or publication["status"] != "WRITTEN"
            ):
                raise ValueError("missing TIFXYZ publication")
            entries = publication["manifest"]["files"]
            verified_file(folder / "tifxyz", "meta.json", entries["meta.json"])
            for name in ("x.tif", "y.tif", "z.tif"):
                files[str(relative / "tifxyz" / name)] = verified_file(
                    folder / "tifxyz", name, entries[name]
                )
            xyz += 1
            partial += int(publication["partial_geometry"])
    if not observed or not xyz:
        raise ValueError("empty rendered product")
    return {
        "field_chunks_sha256": digest_object(field_chunks(root / "field")),
        "render_files_sha256": digest_object(files),
        "render_files": len(files),
        "observed_ct": observed,
        "xyz_components": xyz,
        "partial_geometry_components": partial,
    }


def workflow(run, d):
    out = d / "run"
    ct = d / "demo-ct.zarr"
    with run("demo", "--output", d / "demo", "--device", "cpu") as r:
        assert r["status"] == "COMPLETE" and read(d / "demo/FLAT.json")["charts"] > 0
        assert any((d / "demo/flat").glob("*.png"))
    with run("inspect", ct) as r:
        assert r["shape"] == [24, 32, 56] and r["spacing_xyz"] == [4] * 3
    args = [
        "--source",
        ct,
        "--output",
        out,
        "--device",
        "cpu",
        "--prediction",
        "classical",
        "--threads",
        1,
        "--offline",
        "--cache",
        d / "cache",
        "--reserve-gib",
        0,
        "--flattening-method",
        "default",
        "--chunk",
        64,
        "--field-chunk",
        64,
        "--sweeps",
        1,
        "--seed-stride",
        4,
    ]
    with run("plan", *args) as r:
        assert (
            r["estimated_products_bytes"] > 0
            and r["shape_zyx"] == [24, 32, 56]
            and not out.exists()
        )
    with run("run", *args, "--until", "prepare") as r:
        assert r["status"] == "PAUSED" and set(r["stages"]) == {"prepare"}
    # Use a synthetic empty run state for the prepare continuation. The
    # original run above remains intact and supplies independent resume input.
    partial = out
    out = directory(d / "continuation")
    header = {
        key: r[key]
        for key in (
            "schema",
            "version",
            "implementation_sha256",
            "compat",
            "source",
            "created",
        )
    }
    header.update(
        config=dict(r["config"], output=str(out)),
        stages={},
        status="PAUSED",
        preparation_only=False,
        physical_acceptance=False,
    )
    write(out / "RUN.json", header)
    for stage in ("prepare", "fibres", "field"):
        with run(stage, out) as r:
            receipt = r["stages"][stage]
            assert (
                r["status"] == "PAUSED"
                and sha(out / receipt["receipt"]) == receipt["sha256"]
            )
    levels = out / "surfaces"
    for stage in ("mesh", "flatten", "assemble"):
        with run(stage, out) as r:
            native = r["native_result"]
            assert native["reason"] == "STAGE_LIMIT" and native["until"] == stage
            folders = list(levels.glob("level-*"))
            assert folders
            if stage == "mesh":
                assert any(
                    p.stat().st_size for p in levels.glob("level-*/meshes/*.obj")
                )
            elif stage == "flatten":
                import numpy as np

                charts = list(levels.glob("level-*/charts/*.npz"))
                assert charts
                for path in charts:
                    with np.load(path) as chart:
                        assert (
                            len(chart["uv"]) == len(chart["vertices"]) > 0
                            and np.isfinite(chart["uv"]).all()
                        )
            else:
                mapped = 0
                for folder in folders:
                    with closing(
                        sqlite3.connect(
                            (folder / "work.sqlite").as_uri() + "?mode=ro", uri=True
                        )
                    ) as db:
                        mapped += db.execute(
                            "SELECT count(*) FROM charts WHERE status='MAPPED'"
                        ).fetchone()[0]
                assert mapped > 0
    rendered = {"comparison": "stage_continuation"}
    with run("render", out, evidence=rendered) as r:
        assert r["status"] == "COMPLETE"
        assert (
            sum(
                c["counts"]["observed_ct"]
                for level in r["native_result"]["levels"]
                for c in level["components"]
            )
            > 0
        )
        expected = rendered_products(out)
        rendered.update(expected)
    checkpoint = sha(out / "field/CHECKPOINT.json")
    # Resume a distinct interrupted product. Do not count a completed no-op.
    frozen = sha(partial / "PREPARED.json")
    assert not (partial / "FIELD.json").exists()
    resumed = {"comparison": "restarted_after_prepare"}
    with run("resume", partial, evidence=resumed) as r:
        assert r["status"] == "COMPLETE" and sha(partial / "PREPARED.json") == frozen
        assert (
            len(r["native_result"]["levels"]) > 0
            and sha(out / "field/CHECKPOINT.json") == checkpoint
        )
        actual = rendered_products(partial)
        if actual != expected:
            raise ValueError("restart changed the stored field or render")
        resumed.update(actual)
    with run("status", out) as r:
        assert (
            r["status"] == "COMPLETE"
            and r["stages"] == read(out / "RUN.json")["stages"]
        )


def convergence(run, d):
    from test_field_convergence import workflow_source

    source = workflow_source(d / "src", constant=True)
    with run(
        "field-converge",
        source,
        "--output",
        d / "auto",
        "--field-advice",
        "--max-sweeps",
        3,
        "--global-rtol",
        0.001,
    ) as r:
        assert r["reason"] == "VERIFIED_CONVERGED"
    with run("field-advice", d / "auto") as r:
        latest = r["global_measurements"][-1]
        assert latest["observed_nodes"] == 81 and latest["global_converged"]


def prepared(run, d):
    import numpy as np
    import test_field_workflow as f

    path, cfg = f.prepared(d, constraints=True)
    out = d / "field"
    baseline = {}
    with run(
        "prepared build", "--output", out, "--config", path, evidence=baseline
    ) as r:
        _, values, valid = f.stored(out)
        assert r["status"] == "SWEEP_BUDGET_REACHED" and valid.all()
        reference_chunks = field_chunks(out)
        baseline["field_chunks_sha256"] = digest_object(reference_chunks)
        np.testing.assert_allclose(
            values,
            np.broadcast_to(np.arange(6) * 0.25, values.shape),
            atol=2e-7,
            rtol=0,
        )
    split = d / "split"
    cp = split / "CHECKPOINT.json"

    def interrupted():
        return cp.exists() and read(cp)["progress"].get("next_block") == 1

    initial = f.workflow().run_field(path, split, stop=interrupted)
    assert initial["status"] == "CHECKPOINTED_STOP"
    restart = {}
    with run(
        "prepared resume", "--output", split, "--config", path, evidence=restart
    ) as r:
        _, resumed, support = f.stored(split)
        assert r["status"] == "SWEEP_BUDGET_REACHED" and support.all()
        np.testing.assert_array_equal(values, resumed)
        chunks = field_chunks(split)
        if chunks != reference_chunks:
            raise ValueError("restart changed the field chunks")
        restart["field_chunks_sha256"] = digest_object(chunks)
    before = sha(cp)
    with run("prepared verify", "--output", split, "--config", path) as r:
        assert r["status"] == "VERIFIED" and r["global_converged"]
        assert r["relative_residual"] < cfg["solver"]["rtol"]
        assert r["checkpoint_sha256"] == before == sha(cp)


def surfaces(run, d):
    import test_surface_ranges as ranges
    import test_surface_workflow as surf
    from PIL import Image

    values, observed = ranges.scroll_like()
    field = ranges.chunk_field(d, values, observed)
    path = ranges.config(d, field, [1.37, 2.5, 4.81], tile=3)
    with run(
        "prepared ranges",
        "--config",
        path,
        "--output",
        d / "ranges.json",
        "--ranges-workers",
        1,
    ) as r:
        assert r["admissible_chunks"] > 0
    with run(
        "prepared mesh",
        "--config",
        path,
        "--output",
        d / "mesh",
        "--tile-ranges",
        d / "ranges.json",
    ) as r:
        assert (
            r["status"] == "MESH_READY" and (d / "mesh/level-0000.obj").stat().st_size
        )
    with (
        run(
            "prepared render",
            "--mesh",
            d / "mesh",
            "--output",
            d / "render",
            "--render-width",
            64,
            "--render-height",
            48,
            "--render-reserve-bytes",
            0,
        ),
        Image.open(d / "render/front.png") as image,
    ):
        assert image.size == (64, 48) and image.getbbox()
    path, _ = surf.prepared(directory(d / "planar"))
    with run("prepared surfaces", "--config", path, "--output", d / "full") as r:
        assert r["status"] == "SURFACES_READY" and (d / "full/level-0001.obj").is_file()
        with Image.open(d / "full/renders/front.png") as image:
            assert image.size == (64, 48) and image.getbbox()


def build(run, d):
    with run("winding_field.tifxyz_build", "--backend", "cpu", "--output", d / "cpu"):
        manifest = read(d / "cpu/accelerator.json")
        assert manifest["backend"] == "cpu" and manifest["library_sha256"] == sha(
            d / "cpu/predicates.so"
        )


def tifxyz(run, d):
    from test_tifxyz import physical_source

    field = physical_source(d / "source")
    with run(
        "tifxyz",
        field,
        "--output",
        d / "direct",
        "--levels",
        0,
        "--tolerance-um",
        3,
        "--reserve-disk-gib",
        0,
    ) as r:
        assert r["status"] == "READY"
        import numpy as np
        import tifffile

        z = tifffile.imread(d / "direct/level-0000/z.tif")
        valid = z != -1
        assert valid.any()
        np.testing.assert_allclose(z[valid], 0.5, rtol=0, atol=1e-6)
    before = sha(d / "direct/READY.json")
    with run("verify-tifxyz", d / "direct") as r:
        assert (
            r["status"] == "TIFXYZ_VERIFIED" and sha(d / "direct/READY.json") == before
        )


def progress(run, d):
    # A partial batch has seven iterations beyond the last durable checkpoint.
    batch = directory(d / "batch-000010-test")
    write(d / "STATUS.json", {"status": "RUNNING", "target": 200, "started": 1})
    write(d / "LATEST.json", {"iterations": 10, "energy": 8})
    write(batch / "COMMAND.json", {"prior_iterations": 10})
    (batch / "stdout.log").write_text("PROGRESS 7/10\n[it 7] E = 7.5\n")
    with run("constant-sheet status", "--native", d, "--json") as r:
        assert (r["saved"], r["calculated"], r["energy"]) == (10, 17, 7.5)
        assert r["status"] == "RUNNING" and not r["converged"]


def constant_sheet(run, d):
    import numpy as np
    from test_constant_sheet import extracted, native_fixture

    mesh = extracted(d)
    prepared = d / "prepared"
    axis = write(d / "axis.json", [[0, 0, 0], [0, 0, 6]])
    with run(
        "constant-sheet prepare",
        "--mesh",
        mesh,
        "--w",
        3.5,
        "--centerline",
        axis,
        "--output",
        prepared,
    ):
        receipt = read(prepared / "PREPARED.json")
        assert (
            receipt["source_faces"]
            == receipt["principal_faces"] + receipt["disconnected_faces"]
        )
        assert receipt["principal_faces"] > receipt["disconnected_faces"] > 0
    # A planar map checkpoint is an input to validation. It gives no evidence
    # for executing an external flattening binary.
    native = native_fixture(prepared, d)
    valid = d / "validated"
    with run(
        "constant-sheet validate",
        "--prepared",
        prepared,
        "--native",
        native,
        "--reference-z",
        3,
        "--output",
        valid,
    ) as r:
        assert r["status"] == "MAP_VALIDATED_DIAGNOSTIC" and r["overlap"]["complete"]
        assert r["reference"]["xyz"][2] == 3
    ct = directory(d / "ct")
    write(
        ct / ".zarray",
        {
            "zarr_format": 2,
            "shape": [8] * 3,
            "chunks": [8] * 3,
            "dtype": "|u1",
            "compressor": None,
            "fill_value": 0,
            "filters": None,
            "order": "C",
        },
    )
    z, y, x = np.indices((8, 8, 8))
    (ct / "0.0.0").write_bytes((x + 2 * y + 3 * z).astype("u1").tobytes())
    cfg = write(
        d / "render.json",
        {
            "ct": {"source": str(ct), "voxel_um": 8.64, "level": 0},
            "settings": {
                "output_frame": {
                    "id": "synthetic/world",
                    "voxel_um": 8.64,
                    "origin_xyz_um": [0, 0, 0],
                },
                "app_run": "/unused",
                "cache_dir": str(d / "cache"),
                "cache_mib": 0,
                "memory_gib": 2.0,
                "tile_size": 8,
            },
        },
    )
    sheet = d / "sheet"
    with run(
        "constant-sheet render",
        "--validated",
        valid,
        "--config",
        cfg,
        "--output",
        sheet,
    ):
        check = read(sheet / "VERIFIED.json")
        assert check["max_pixel_error"] == 0 and check["scalar_and_xyz_spotchecks"] > 0


def atlas(run, d):
    from test_sheet_atlas import sheet

    source = sheet(d / "source", -60)
    atlas = d / "atlas"
    with run(
        "sheet-atlas build",
        "--sheets",
        source,
        "--output",
        atlas,
        "--disk-reserve-gib",
        0,
    ) as r:
        assert r["sheets"] == 1 and r["status"] == "VISUAL_ATLAS_READY"
    with run("sheet-atlas query", atlas, 1, 1) as r:
        assert r["w"] == -60 and r["xyz"] == [98.0, 222.0, 1006.0]
    with run("sheet-atlas verify", "--atlas", atlas) as r:
        assert r["status"] == "FULL_ATLAS_DELIVERY_VERIFIED" and r["tiles"] > 0


def ranges(run, d):
    from test_range_pieces import owned, range_faces, request

    cfg = write(d / "request.json", request(d, 6))
    first, other = d / "first", d / "other"
    with run(
        "extract-range", "--config", cfg, "--w-range", -66, -62, "--output", first
    ) as r:
        assert (
            r["status"] == "RANGE_READY" and len(range_faces(first)) == r["faces"] > 0
        )
    # An independent fixture supplies the other half of the interval.
    from winding_field.range_surface import extract_range

    extract_range(read(cfg), [-62, -59], other)
    joined = d / "joined"
    with run("join-ranges", other, first, "--output", joined):
        faces = range_faces(joined)
        assert faces == range_faces(first) | range_faces(other)
    cut = d / "cut"
    with run("cut-range", joined, "--output", cut, "--max-turns", 2) as r:
        assert (
            r["pieces_with_geometry"] >= 2
            and owned(cut, read(cut / "PIECES.json")) == faces
        )


def calibration(run, d):
    from test_spiral_calibration import request

    cfg = write(d / "cfg.json", request(d))
    with run(
        "calibrate-spiral",
        "--config",
        cfg,
        "--slab-um",
        16,
        "--smooth-um",
        32,
        "--output",
        d / "c",
    ):
        report = read(d / "c/SPIRAL-CALIBRATION.json")
        assert (
            report["sheet_step"]["source"] == "geometry"
            and report["h"]["value"] is None
        )
        assert len(read(d / "c/recipe.json")["umbilicus"]) >= 2


def correction(run, d):
    import numpy as np
    from test_correction_workflow import DRIFT, chains, recipe
    from test_spiral_calibration import write_afv

    cfg = write(d / "input.json", recipe(d))
    write_afv(d / "fibres.afv", [(i, p[::10]) for i, p in chains()], spacing_um=2.0)
    with run(
        "correct-field",
        "--config",
        cfg,
        "--fibres-afv",
        d / "fibres.afv",
        "--fibre-family",
        "H",
        "--model",
        "affine",
        "--fibre-step-um",
        2,
        "--fibre-r-min-um",
        8,
        "--lags-um",
        8,
        20,
        40,
        "--decision-lag-um",
        20,
        "--delta",
        0.3,
        "--gradient-cap",
        0.2,
        "--seed",
        0,
        "--max-fibres",
        60000,
        "--bootstrap",
        200,
        "--output",
        d / "corrected",
    ):
        correction = read(d / "corrected/CORRECTION.json")
        np.testing.assert_allclose(
            correction["model"]["gradient"], [0, 0, -DRIFT], atol=1e-3
        )
    with run(
        "extract-spiral",
        "--config",
        cfg,
        "--turns",
        2,
        2,
        "--nth",
        128,
        "--slab",
        12,
        "--min-area-mm2",
        0,
        "--correction",
        d / "corrected",
        "--output",
        d / "spiral",
    ):
        result = read(d / "spiral/SPIRAL.json")
        assert result["correction"] == {
            "sha256": correction["sha256"],
            "status": "GAIN",
        }
        assert any((d / "spiral").rglob("x.tif"))


def crossings(run, d):
    import numpy as np
    import test_spiral_crossings as c

    cfg = write(
        d / "field.json",
        {"field": c.descriptor(d, c.cylinders()), "geometry": c.geometry()},
    )
    with run(
        "export-spiral-crossings",
        "--field-config",
        cfg,
        "--fit-voxel-um",
        5,
        "--seed-spacing",
        8,
        "--max-ray-um",
        400,
        "--block-nodes",
        16,
        "--edge-trim",
        1,
        "--workers",
        1,
        "--output",
        d / "output",
    ) as r:
        store = c.sc.load(d / "output")
        points, _ = c.crossing_points(store)
        um = points[:, ::-1] * 5
        cx, cy = c.centre_um()
        assert (
            r["rays"] > 20
            and np.max(
                np.abs(
                    np.hypot(um[:, 0] - cx, um[:, 1] - cy)
                    - (store["crossing_level"] - 0.3) * c.SHEET
                )
            )
            < 1
        )


def uvw(run, d):
    import numpy as np
    import tifffile
    from test_uvw_pipeline import inputs

    a = inputs(d)
    with run(
        "export-uvw",
        "--field-config",
        a.field_config,
        "--reference-sheet",
        a.reference_sheet,
        "--levels",
        34,
        35,
        36,
        "--source",
        a.source,
        "--output",
        a.output,
        "--canvas-samples",
        7,
    ) as r:
        assert r["status"] == "UVW_READY_DIAGNOSTIC"
        path = d / "output/level-0000/tifxyz"
        np.testing.assert_allclose(
            tifffile.imread(path / "x.tif")[3], np.linspace(1, 4, 7)
        )
        np.testing.assert_allclose(
            tifffile.imread(path / "y.tif")[:, 3], np.linspace(4, 1, 7)
        )
        np.testing.assert_allclose(tifffile.imread(path / "z.tif"), 2.0)


def surface(run, d):
    import numpy as np
    from test_surface_export import metadata

    field = np.indices((5, 6, 7))[0].astype(float)
    meta = write(d / "metadata.json", metadata(field.shape, (0, 0, 0), (1, 1, 1)))
    np.save(d / "field.npy", field)
    np.save(d / "ct.npy", field * 10)
    with run(
        "surface-export",
        "--field",
        d / "field.npy",
        "--metadata",
        meta,
        "--level",
        2.5,
        "--output",
        d / "surface",
        "--pitch",
        0.5,
        "--ct",
        d / "ct.npy",
        "--ct-metadata",
        meta,
        "--depth-offsets",
        -0.5,
        0,
        0.5,
    ):
        assert read(d / "surface/receipt.json")["status"] == "EXPORTED_UNCERTIFIED"
        with np.load(d / "surface/ct_stack.npz") as stack:
            assert set(np.unique(stack["values"][stack["valid"]])) == {20, 25, 30}


def visuals(run, d):
    import numpy as np
    import test_ct_visuals as v

    case = v.visual_case.__wrapped__(d)
    name, *args = v.arguments(case)
    with run(name, *args):
        field = np.load(case["field"])
        with np.load(d / "run/ct-winding-samples.npz") as samples:
            for plane, axis in [("XY", 0), ("XZ", 1), ("YZ", 2)]:
                expected = np.take(field, field.shape[axis] // 2, axis=axis) / 2
                np.testing.assert_allclose(samples[plane + "_candidate"], expected)
                with np.load(case["archive"] / (plane + "-samples.npz")) as ref:
                    np.testing.assert_array_equal(samples[plane + "_ct"], ref["ct"])


def patches(run, d):
    import numpy as np
    import tifffile

    np.save(d / "field.npy", np.broadcast_to(np.arange(40.0), (3, 3, 40)))
    meta = write(
        d / "field.json",
        {
            "frame": "test/world",
            "origin_xyz": [0] * 3,
            "spacing_xyz": [1] * 3,
            "shape_zyx": [3, 3, 40],
            "step": 2,
        },
    )
    patch = directory(d / "patch")
    write(patch / "meta.json", {"format": "tifxyz", "uuid": "synthetic"})
    for axis in "xyz":
        tifffile.imwrite(
            patch / f"{axis}.tif",
            np.arange(40.0)[None, :] if axis == "x" else np.ones((1, 40)),
        )
    with run(
        "patch-visuals",
        "--field",
        d / "field.npy",
        "--metadata",
        meta,
        "--patch",
        patch,
        "--patch-frame",
        "test/world",
        "--margin",
        0,
        "--output",
        d / "scores.json",
    ):
        report = read(d / "scores.json")["patches"][0]
        assert report["covered_points"] == 40 and report["within_1_sheet_pct"] == 10
        assert (d / "scores_synthetic.png").stat().st_size > 0


def density(run, d):
    from test_counted_density import write_manifest

    path = write_manifest(d, (64, 64, 128))
    with run(
        "scroll counted-density",
        "--lasagna-input",
        path,
        "--output",
        d / "counted",
        "--tile",
        64,
        "--device",
        "cpu",
    ) as r:
        assert r["status"] == "COUNTED_READY" and r["computed"] == 2
        assert abs(r["mean_sheet_spacing_um"] / (16 * 17.28) - 1) < 0.2


def merge(run, d):
    import numpy as np
    from test_scroll import GRID, plan_two_biased_tiles, truth
    from winding_field.field import open_field

    plan, _ = plan_two_biased_tiles(d, bias=(-0.2, 0.3, 0.1))
    with run("scroll merge", plan, "--output", d / "merged", "--workers", 1) as r:
        with open_field(d / "merged") as source:
            values, valid = source.read([0] * 3, GRID["shape_zyx"])
        assert valid.all() and r["worst_seam_p95_abs_dW"] <= 0.002
        assert np.ptp(values - truth(np.arange(320))) <= 1e-5


def tile_residual(root, identity, values, observed):
    """Rebuild the one-chunk fixture's normal equations from the installed inputs."""
    import numpy as np
    from field_constraints import combine_constraints
    from winding_field import field, global_residual, winding_surface

    config = read(root / "RUN.json")["config"]
    source = identity["source_identity"]
    geometry = source["geometry"]
    meta = read(root / "PREPARED.json")
    fibres = read(root / "FIBRES.json")
    assert identity["rtol"] == config["rtol"] == 1e-6, "changed tolerance"
    assert identity["device"] == config["device"] == "cpu"
    assert identity["dtype"] == "float64"
    assert source["algorithm"] == "physical-trilinear-prior-v2"
    assert identity["boundary"] == "natural-zero-gauge"
    assert identity["constraints"] == "caller-bound-provider"
    assert config["field_orientation"] == "tile-sync"
    assert source["orientation"]["rule"] == "tile-sync-v1"
    assert source["fibre_weight"] == config["fibre_weight"] == 1.0
    stencil, audit = winding_surface.model_constraints(root, geometry, config)
    assert audit == source["winding_model_constraints"]
    assert audit["phase_pairs"] == audit["embedding_pairs"] == 2048
    assert audit["phase_pair_weight"] == 1 and audit["embedding_pair_weight"] == 0.5
    # Every row is internal to this tile. Never use this for partial boxes.
    lo = np.zeros(3, dtype=int)
    hi = np.asarray(values.shape)
    assert max(values.shape) <= identity["chunk"]
    uri = (root / "fibres/fibres.sqlite").resolve().as_uri() + "?mode=ro"
    with (
        closing(field.Tiles(root / "maps", readonly=True)) as maps,
        closing(sqlite3.connect(uri, uri=True)) as db,
    ):
        assert maps.identity() == source["maps"] == meta["tiles_sha256"]
        cal = field.calibration(maps, meta)
        assert cal == source["calibration"]
        target, weights, valid = field.sample_prior(
            maps, meta, geometry, cal, lo, hi, orientation="tile-sync"
        )
        np.testing.assert_array_equal(valid, observed)
        rows = field._constraint_rows(
            db, meta, fibres, geometry, maps, lo, hi, source["fibre_weight"]
        )
    assert rows.matrix.shape == (60, values.size)

    def constraints(start, end, read_nodes):
        assert np.array_equal(start, lo) and np.array_equal(end, hi)
        model = stencil.restrict(start, end, read_nodes)
        assert model.matrix.shape == (4096, values.size)
        return combine_constraints([rows, model])

    result = global_residual.verify(
        values.shape,
        identity["chunk"],
        geometry["spacing_xyz"],
        lambda start, end: values,
        lambda start, end: (target, weights, valid, {"maps": source["maps"]}),
        constraints=constraints,
        rtol=identity["rtol"],
    )
    assert result["global_converged"] is True, f"global residual failed: {result}"
    assert result["free_nodes"] == values.size - 1
    assert result["observed_nodes"] == int(observed.sum())
    return result


def tile_product(plan, shape, spacing, frame):
    """Verify the one-tile, five-sheet fixture independently of the job status."""
    import numpy as np
    from field_store import BlockStore

    root = plan / "tiles/000-000-000"
    report = read(root / "FIELD.json")
    assert report["status"] == "FIELD_READY"
    assert report["solver"]["local_solves_converged"] is True
    assert report["solver"]["nonconverged_solves"] == 0
    assert report["fibre_constraint_rows"] == 60
    field = root / "field"
    digest = sha(field / "CHECKPOINT.json")
    assert digest == report["checkpoint_sha256"]
    manifest = read(field / "CHECKPOINT.json")
    identity = manifest["identity"]
    assert manifest["shape"] == identity["shape"] == list(shape)
    assert identity["spacing_xyz"] == spacing
    assert identity["origin_xyz"] == [0, 0, 0]
    assert manifest["chunk"] == identity["chunk"] == 64
    assert set(manifest["chunks"]) == {"0-0-0"}
    source = identity["source_identity"]
    assert source["geometry"] == report["geometry"]
    assert report["geometry"]["frame"] == frame
    assert report["geometry"]["shape_zyx"] == list(shape)
    assert report["geometry"]["spacing_xyz"] == spacing
    assert read(root / "RUN.json")["fibres_input"]["sha256"] == sha(
        plan / "fibres/000-000-000.afv"
    )
    assert (
        source["fibres"]
        == read(root / "FIBRES.json")["sha256"]
        == sha(root / "fibres/fibres.sqlite")
    )
    winding = read(root / "WINDING_SURFACE.json")
    assert winding["manifest_sha256"] == sha(plan.parent / "tiles.json")
    assert winding["tile_hashes"]["tile"] == sha(plan.parent / "tile.npz")
    assert source["orientation"] == report["orientation"]
    assert source["orientation"]["winding_surface_sha256"] == sha(
        root / "WINDING_SURFACE.json"
    )
    with BlockStore(field, shape, 64, identity, resume=True) as store:
        assert store.verify().checkpoint_sha256 == digest
        values = store.read((0, 0, 0), shape)
        observed = store.read_observed((0, 0, 0), shape)
    assert sha(field / "CHECKPOINT.json") == digest
    assert np.isfinite(values).all() and values[0, 0, 0] == 0
    # Synthetic phase (x - 2) / 4 has valleys at multiples of four.
    expected = np.broadcast_to(np.arange(shape[2]) % 4 != 0, shape)
    np.testing.assert_array_equal(observed, expected)
    assert (np.diff(values, axis=2) > 0).all()
    centres = values[:, :, 2::4]
    turns = centres - centres[0, 0, 0]
    indices = np.broadcast_to(np.arange(5), turns.shape)
    assert (np.abs(turns - indices) < 0.5).all(), "incorrect sheet assignment"
    return {
        "checkpoint_sha256": digest,
        "chunk_sha256": manifest["chunks"]["0-0-0"]["sha256"],
        "observed_nodes": int(observed.sum()),
        "sheet_centres": int(turns.size),
        "max_turn_error": float(np.abs(turns - indices).max()),
        "independent_residual": tile_residual(root, identity, values, observed),
        "global_converged": report["global_converged"],
        "physical_acceptance": report["physical_acceptance"],
    }


def tiles(run, d):
    import numpy as np
    from avf_spline_generator.afv import export_afv
    from ct_fixture import write_ct
    from test_winding_surface_cli import (
        _synthetic_tile_fields,
        _write_npz_manifest_tile,
    )
    from winding_field.io import Volume
    from winding_field.util import digest

    shape = (16, 16, 20)
    spacing = [9.6] * 3
    source = write_ct(
        d / "ct.zarr", np.full(shape, 120, np.uint8), spacing=spacing, chunk=16
    )
    volume = Volume(source)
    try:
        frame = digest(volume.identity)
        plan_identity = hashlib.sha256(
            json.dumps(volume.identity, sort_keys=True, default=str).encode()
        ).hexdigest()
    finally:
        volume.close()
    samples = _synthetic_tile_fields(shape, x_offset=0, spacing=9.6)
    tile = _write_npz_manifest_tile(d / "tile.npz", "tile", [0] * 3, spacing, samples)
    manifest = write(
        d / "tiles.json",
        {
            "schema": "winding-tiles-v1",
            "frame": frame,
            "voxel_um": 9.6,
            "spacing_xyz": spacing,
            "tiles": [tile],
        },
    )
    fibres = [
        (1, (np.array([[x, y, 8.0] for y in range(2, 15, 2)]) - 0.5) / 2)
        for x in (2, 6, 10, 14)
    ]
    afv = d / "fibres.afv"
    export_afv(fibres, afv, voxel_um=9.6, origin_xyz=[0.0] * 3, volume_shape=shape)
    geom = write(
        d / "geometry.json",
        {"source": str(source), "origin_xyz_um": [0.0] * 3, "spacing_xyz_um": spacing},
    )
    plan = d / "plan"
    planned = {}
    with run(
        "scroll plan",
        "--surface-model",
        "winding-surface",
        "--source",
        source,
        "--voxel-um",
        9.6,
        "--field-spacing-um",
        9.6,
        "--tile-nodes",
        64,
        "--overlap-nodes",
        16,
        "--fibres",
        afv,
        "--fibres-geometry",
        geom,
        "--winding-tiles",
        manifest,
        "--device",
        "cpu",
        "--threads",
        1,
        "--import-workers",
        1,
        "--sweeps",
        1,
        "--run-arg=--reserve-gib",
        "--run-arg=0",
        "--run-arg=--maxiter",
        "--run-arg=300",
        "--output",
        plan,
        evidence=planned,
    ) as r:
        assert r["status"] == "PLANNED" and r["supported_tiles"] == 1
        document = read(plan / "TILES.json")
        assert document["ct"]["identity_sha256"] == plan_identity
        assert document["grid"]["shape_zyx"] == list(shape)
        assert document["grid"]["spacing_um"] == spacing[0]
        (tile_spec,) = document["tiles"]
        assert tile_spec["id"] == "000-000-000" and tile_spec["supported"] is True
        assert tile_spec["nodes_lo"] == [0, 0, 0]
        assert tile_spec["nodes_hi"] == [n - 1 for n in shape]
        assert tile_spec["fibres"]["fibres"] == len(fibres)
        planned["plan_sha256"] = sha(plan / "TILES.json")
        planned["afv_sha256"] = sha(plan / "fibres/000-000-000.afv")
    product = planned.copy()
    with run("scroll tiles", plan, "--jobs", 1, evidence=product) as r:
        assert r["status"] == "TILES_DONE" and r["DONE"] == 1
        assert sha(plan / "TILES.json") == product["plan_sha256"]
        assert sha(plan / "fibres/000-000-000.afv") == product["afv_sha256"]
        product.update(tile_product(plan, shape, spacing, frame))


def scroll_surface_inputs(root, model):
    """Two overlapping 32-voxel windows. One field node per two CT voxels."""
    import numpy as np
    from avf_spline_generator.afv import export_afv
    from ct_fixture import write_ct
    from winding_field import scroll
    from winding_field.io import Volume
    from winding_field.util import digest

    shape = (32, 32, 56)
    spacing = [9.6] * 3
    z, y, x = np.indices(shape)
    data = (x + 2 * y + 3 * z).astype("u1")
    source = write_ct(root / "ct.zarr", data, spacing=spacing)
    volume = Volume(source)
    try:
        frame = digest(volume.identity)
    finally:
        volume.close()
    fibres = root / "fibres.afv"
    export_afv(
        [
            (1, (np.array([[x0, j, 8.0] for j in range(2, 28, 2)]) - 0.5) / 2)
            for x0 in (8, 32, 48)
        ],
        fibres,
        voxel_um=9.6,
        origin_xyz=[0.0] * 3,
        volume_shape=shape,
    )
    geometry = write(
        root / "geometry.json",
        {
            "source": str(source),
            "origin_xyz_um": [0.0] * 3,
            "spacing_xyz_um": spacing,
        },
    )
    plan = root / "plan"
    request = scroll.ScrollPlan(
        source=str(source),
        voxel_um=9.6,
        field_spacing_um=19.2,
        tile_nodes=64,
        overlap_nodes=16,
        fibres=str(fibres),
        fibres_geometry=str(geometry),
        output=str(plan),
        surface_model="winding-surface",
        winding_model_path=str(model),
        winding_tile_size=32,
        winding_overlap=8,
        winding_batch=1,
        device="cpu",
    )
    assert request.execute()["supported_tiles"] == 1
    section = read(plan / "winding-surface/PLAN.json")
    assert section["ratio"] == 2 and section["frame"] == frame
    assert [w["lo_zyx"] for w in section["windows"]] == [[0, 0, 0], [0, 0, 24]]
    return plan, frame, data


def check_surface_maps(folder, frame, data, encoder, checkpoint_sha):
    """Compare the reduced store against full-resolution, single-window inference."""
    import numpy as np
    from winding_field.util import digest
    from winding_field.workflow import implementation_sha
    from winding_surface_observations import (
        orient_tile_normals_to_phase,
        tile_feather_weights,
    )

    receipt = read(folder / "winding_receipt.json")
    assert receipt["schema"] == "winding-python-receipt-v2"
    assert receipt["manifest_sha256"] == sha(folder / "winding_tiles.json")
    identity = receipt["identity"]
    assert identity == {
        "schema": "winding-python-run-v2",
        "plan_sha256": sha(folder / "PLAN.json"),
        "tiles_plan_sha256": sha(folder.parent / "TILES.json"),
        "volume_sha256": frame,
        "checkpoint_sha256": checkpoint_sha,
        "implementation_sha256": implementation_sha(),
        "interpreter_sha256": sha(Path(sys.executable)),
    }
    records = hashlib.sha256()
    manifest = read(folder / "winding_tiles.json")
    assert manifest["frame"] == frame and manifest["schema"] == "winding-tiles-v1"
    assert manifest["model"] == "atlas-winding-scroll-reduced-v1"
    assert manifest["checkpoint_sha256"] == checkpoint_sha
    assert manifest["spacing_xyz"] == [19.2] * 3
    signs = manifest["tile_signs"]
    assert len(signs) == 2 and all(type(s) is int and abs(s) == 1 for s in signs)
    hashes = []
    for idx, (offset, entry) in enumerate(zip((0, 24), manifest["tiles"], strict=True)):
        name = f"w0000_0000_{idx:04d}"
        assert entry["id"] == name and entry["path"] == f"tiles/{name}.npz"
        assert entry["shape_zyx"] == [16] * 3 and entry["origin_xyz"] == [
            offset * 9.6,
            0,
            0,
        ]
        window = np.ascontiguousarray(data[:, :, offset : offset + 32])
        archive = folder / entry["path"]
        sidecar = read(archive.with_suffix(".json"))
        records.update(sha(archive.with_suffix(".json")).encode())
        assert sidecar["schema"] == "winding-python-window-v2"
        assert sidecar["id"] == name and sidecar["ct_dtype"] == window.dtype.str
        assert sidecar["run_sha256"] == digest(identity)
        assert sidecar["profile"]["device"] == "cpu"
        assert sidecar["lo_zyx"] == [0, 0, offset] and sidecar["shape_zyx"] == list(
            window.shape
        )
        assert sidecar["ct_sha256"] == hashlib.sha256(window.tobytes()).hexdigest()
        assert sha(archive) == sidecar["sha256"] == entry["sha256"]
        hashes.append(entry["sha256"])
        ref = encoder.predict(window)
        prob, phase = ref["surface_prob"], ref["phase"]
        aligned, grad = orient_tile_normals_to_phase(
            ref["normal_xyz"], phase, prob, [9.6] * 3
        )
        node = (slice(None, None, 2),) * 3
        with np.load(archive, allow_pickle=False) as result:
            assert all(np.isfinite(result[key]).all() for key in result.files)
            np.testing.assert_array_equal(result["surface_prob"], prob[node])
            np.testing.assert_array_equal(result["phase"], phase[node])
            np.testing.assert_array_equal(
                result["feather"], tile_feather_weights(window.shape)[node]
            )
            np.testing.assert_array_equal(
                result["embedding"], ref["embedding"][node].astype(np.float16)
            )
            np.testing.assert_allclose(
                result["normal_xyz"], aligned[node], rtol=0, atol=2e-7
            )
            np.testing.assert_allclose(
                result["grad_phi_xyz"], grad[node], rtol=0, atol=1e-12
            )
    assert receipt["records_sha256"] == records.hexdigest()
    return hashes


def scroll_surface(run, d):
    from winding_field import models

    model = Path(os.environ["SPREZZATURA_WINDING_MODEL"]).resolve(strict=True)
    models.verify_checkpoint(model, prediction="winding-surface")
    plan, frame, data = scroll_surface_inputs(d, model)
    section = plan / "winding-surface/PLAN.json"
    manifest = section.parent / "winding_tiles.json"
    evidence = {
        "model_sha256": models.WINDING_SURFACE_MODEL_SHA,
        "plan_sha256": sha(plan / "TILES.json"),
        "windows_sha256": sha(section),
        "backend": "cpu",
    }
    assert not manifest.exists() and not (section.parent / "tiles").exists()
    with run("scroll surface", plan, "--gpus", "", evidence=evidence) as result:
        assert result["status"] == "READY" and Path(result["manifest"]) == manifest
        assert sha(section) == evidence["windows_sha256"]
        assert sha(plan / "TILES.json") == evidence["plan_sha256"]
        encoder = models.WindingSurfaceEncoder(path=model, device="cpu", offline=True)
        hashes = check_surface_maps(
            section.parent, frame, data, encoder, evidence["model_sha256"]
        )
        evidence.update(
            tile_sha256=hashes,
            manifest_sha256=sha(manifest),
            receipt_sha256=sha(section.parent / "winding_receipt.json"),
            physical_acceptance=False,
        )


def renders(run, d):
    import numpy as np
    from ct_fixture import write_ct
    from test_native_geometry import plane_bundle

    mesh = plane_bundle(d, nx=9, ny=7)
    z, y, x = np.indices((12, 13, 15))
    ct = write_ct(d / "ct.zarr", (x + 2 * y + 3 * z).astype("u1"))
    out = directory(d / "renders")
    with run(
        "scroll render-ct",
        "--mesh",
        mesh,
        "--source",
        ct,
        "--render-pitch-um",
        0.5,
        "--thickness-um",
        0,
        "--decimate",
        2,
        "--decimate-min-faces",
        100,
        "--flattening-method",
        "default",
        "--cache",
        d / "cache",
        "--offline",
        "--output",
        out / "level-0000",
    ) as r:
        assert (
            r["status"] == "COMPLETE"
            and sum(c["counts"]["observed_ct"] for c in r["components"]) > 0
        )
        np.testing.assert_allclose(
            r["components"][0]["ct_value_range"], [20.0, 40.0], atol=1e-6
        )
    # The site consumes a set of levels. The single-level renderer produces
    # LEVEL.json and SCROLL-RENDER.json. Supply its index as a separate input.
    write(out / "SHEETS.json", {"levels": {"level-0000": {"level_value": 4.0}}})
    with run("scroll site", out, "--output", d / "site") as r:
        assert (
            r["status"] == "SITE_READY"
            and r["levels"] > 0
            and any((d / "site/dzi").rglob("*.png"))
        )


def export(run, d):
    import numpy as np
    from test_native_geometry import plane_bundle

    mesh = plane_bundle(d, nx=9, ny=7)
    with run(
        "export-sheets",
        "--mesh-bundle",
        mesh,
        "--flattening-solver",
        "lscm",
        "--scope",
        "sheet",
        "--stages",
        "uv",
        "--disk-reserve-gib",
        1,
        "--process-tree-gib",
        3,
        "--memory-gib",
        2,
        "--output-frame-id",
        "test",
        "--output-voxel-um",
        1,
        "--output-origin-xyz-um",
        0,
        0,
        0,
        "--output",
        d / "uv",
    ) as r:
        assert r["status"] == "UV_READY_DIAGNOSTIC"
        with np.load(next((d / "uv").rglob("map.npz"))) as z:
            assert np.isfinite(z["uv"]).all() and len(z["faces"]) == 96


def checkpoint(run, d):
    from winding_field.models import QUAL_MODEL_SHA

    model = Path(os.environ["SPREZZATURA_QUAL_MODEL"]).resolve(strict=True)
    if not model.is_file():
        raise ValueError("Local model file required")
    evidence = {}
    with run(
        "models", "--prediction", "qual-v2", "--path", model, evidence=evidence
    ) as r:
        assert r["prediction"] == "qual-v2"
        assert r["sha256"] == sha(model) == QUAL_MODEL_SHA
        evidence["model_sha256"] = r["sha256"]


def checkpoint_recipe(environ):
    recipe = environ.get("SPREZZATURA_CHECKPOINT_RECIPE", "installed-2f89bfc9")
    if recipe not in ("installed-2f89bfc9", "historical"):
        raise ValueError("unknown checkpoint recipe")
    if not environ.get("SPREZZATURA_CHECKPOINT_APP"):
        raise ValueError("checkpoint launcher required")
    return recipe


def historical(run, d):
    from winding_field.flattening import flatboi_checkpoint
    from winding_field.flattening.patches import check_flatboi

    recipe = checkpoint_recipe(os.environ)
    app = Path(os.environ["SPREZZATURA_CHECKPOINT_APP"]).resolve(strict=True)
    native = check_flatboi(app, recipe, offline=True)
    runner = sha(Path(flatboi_checkpoint.__file__))
    evidence = {k: native[k] for k in ("recipe", "launcher_sha256", "binary_sha256")}
    evidence["runner_sha256"] = runner
    launcher = ["--app-run", app, "--native-recipe", recipe]
    prepared = d.parent / "constant_sheet/prepared"
    root = d / "native"
    with run(
        "constant-sheet flatten",
        *launcher,
        "--prepared",
        prepared,
        "--iterations",
        10,
        "--batch-iterations",
        10,
        "--output",
        root,
        evidence=evidence,
        diagnostic=root / "STATUS.json",
    ):
        status = read(root / "STATUS.json")
        assert status["status"] == "NATIVE_FINISHED_PENDING_QUALITY_VALIDATION"
        assert status["physical_acceptance"] is False
        identity = read(root / "IDENTITY.json")
        latest, obj = flatboi_checkpoint.load_checkpoint(root, identity)
        assert latest is not None and latest == status["checkpoint"]
        assert identity["app_sha256"] == native["launcher_sha256"]
        assert identity["binary_sha256"] == native["binary_sha256"]
        assert identity["runner_sha256"] == runner
        assert identity["source_prepared_sha256"] == sha(prepared / "PREPARED.json")
        assert identity["source_map_sha256"] == sha(prepared / "initial-map.npz")
        assert identity["source_obj_sha256"] == sha(prepared / "inputmesh.obj")
        assert 0 < latest["iterations"] == status["iterations"] <= 10
        assert latest["iterations"] == 10 or latest["converged"]
        assert latest["obj_sha256"] == sha(obj)
        evidence.update(
            obj_sha256=latest["obj_sha256"],
            iterations=latest["iterations"],
            identity_sha256=sha(root / "IDENTITY.json"),
            latest_sha256=sha(root / "LATEST.json"),
        )
    target = d / "import"
    with run(
        "constant-sheet import-native",
        "--prepared",
        prepared,
        *launcher,
        "--native",
        root,
        "--runner-sha256",
        runner,
        "--output",
        target,
        evidence=evidence,
    ):
        receipt = read(target / "IMPORTED.json")
        assert receipt["source_identity_sha256"] == evidence["identity_sha256"]
        assert receipt["source_latest_sha256"] == evidence["latest_sha256"]
        assert receipt["checkpoint"] == latest
        assert receipt["physical_acceptance"] is False
        imported = dict(identity, import_sha256=sha(target / "IMPORTED.json"))
        assert read(target / "IDENTITY.json") == imported
        copied, copy = flatboi_checkpoint.load_checkpoint(target, imported)
        assert copied == dict(latest, identity=imported, obj="imported/checkpoint.obj")
        assert read(target / "STATUS.json")["status"] == "IMPORTED_CHECKPOINT"
        assert sha(copy) == latest["obj_sha256"] == copied["obj_sha256"]
        evidence.update(
            import_sha256=imported["import_sha256"],
            imported_latest_sha256=sha(target / "LATEST.json"),
        )


BASE = (
    diagnostics,
    prepared,
    surfaces,
    convergence,
    workflow,
    ranges,
    calibration,
    correction,
    crossings,
    uvw,
    surface,
    visuals,
    patches,
    density,
    tiles,
    merge,
    renders,
    build,
    export,
    atlas,
    progress,
    constant_sheet,
    tifxyz,
)


def fingerprints(folder):
    files = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise ValueError("unexpected symbolic link in group workspace")
        if path.is_file():
            files[str(path.relative_to(folder))] = sha(path)
    return files


def digest_object(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def observe_product(name, folder, before, result):
    """Bind changes at the assertion boundary, before any continuation."""
    after = fingerprints(folder)
    changes = {k: v for k, v in after.items() if before.get(k) != v}
    product = {
        "kind": "FILE_CHANGE" if changes else "RESPONSE",
        "response_sha256": digest_object(result),
        "changed_files": len(changes),
        "changes_sha256": digest_object(changes),
    }
    state = result.get("status") if isinstance(result, dict) else None
    if isinstance(result, dict) and (result.get("skipped") or result.get("fallback")):
        raise ValueError("skipped operation or fallback")
    if name in INTERMEDIATE and state != INTERMEDIATE[name]:
        raise ValueError("unexpected checkpoint status")
    if state not in INTERMEDIATE.values():
        return product
    product["kind"] = "CHECKPOINT"
    if name == "constant-sheet status":
        # Read-only progress measurement. No new completed batch is expected.
        keys = ["STATUS.json", "LATEST.json", "batch-000010-test/stdout.log"]
        if any(before[key] != after[key] for key in keys):
            raise ValueError("status changed the interrupted batch")
    elif name in ("prepared build", "prepared resume"):
        keys = [
            "field/CHECKPOINT.json"
            if name == "prepared build"
            else "split/CHECKPOINT.json"
        ]
    elif name in ("run", "prepare", "fibres", "field"):
        prefix = "run/" if name == "run" else "continuation/"
        stage = result["stages"]["prepare" if name == "run" else name]
        keys = [prefix + "RUN.json", prefix + stage["receipt"]]
        if after[keys[-1]] != stage["sha256"]:
            raise ValueError("changed stage receipt")
    elif name in ("mesh", "flatten", "assemble"):
        suffix = {"mesh": ".obj", "flatten": ".npz", "assemble": "work.sqlite"}[name]
        keys = [
            k
            for k in changes
            if k.startswith("continuation/surfaces/") and k.endswith(suffix)
        ]
    else:
        raise ValueError("unexpected checkpoint")
    if not keys or (
        name != "constant-sheet status" and not any(key in changes for key in keys)
    ):
        raise ValueError("missing checkpoint product")
    product["checkpoint_sha256"] = {key: after[key] for key in keys}
    return product


def inventory(folder):
    """Hash the whole synthetic group workspace, including its input fixtures."""
    files = fingerprints(folder)
    return {
        "files": len(files),
        "workspace_sha256": digest_object(files),
    }


def provenance(suite, group, root):
    return {
        "group": group,
        "identity": suite.identity,
        "runner_sha256": sha(Path(__file__)),
        "matrix_sha256": sha(MATRIX),
        "inventory": inventory(root / group),
    }


def group_record(suite, group, root):
    return {
        **provenance(suite, group, root),
        "errors": suite.errors,
        "rows": [
            row
            for row in [*suite.rows.values(), suite.extension]
            if row["status"] != "NOT_RUN"
        ],
    }


def run_group(group, root):
    """Spawn target. Never start the outer campaign from a pool worker."""
    suite = Replay()
    suite.identity = installed()
    suite.exercise(group, root)
    name = group.__name__
    with (root / f"{name}.json").open("x") as out:
        json.dump(group_record(suite, name, root), out, allow_nan=False)


def validate_observation(row, workspace=None):
    """Never infer a finished product from a host checkpoint or changed file."""
    product = row.get("product")
    if type(row["exit_code"]) is not int or row["exit_code"] != 0 or not product:
        raise ValueError("missing successful dispatch or product")
    route = row["host_path"]
    state = row.get("observed", {}).get("status")
    if state in (
        "FAIL",
        "FAILED",
        "ERROR",
        "SKIP",
        "SKIPPED",
        "CHECKPOINTED_STOP",
        "PARTIAL",
        "INCOMPLETE",
        "BLOCKED",
        "NOT_RUN",
        "CANCELLED",
        "RESOURCE_UNAVAILABLE",
    ) or any(
        source.get("skipped") or source.get("fallback")
        for source in (row, row.get("observed", {}), product)
    ):
        raise ValueError("unsuccessful operation")
    expected = INTERMEDIATE.get(route)
    files = product.get("checkpoint_sha256", {})
    changes = product["changed_files"]
    if type(changes) is not int or changes < 0:
        raise ValueError("invalid change count")
    if bool(changes) == (product["changes_sha256"] == digest_object({})):
        raise ValueError("inconsistent change inventory")
    if expected:
        if (
            state != expected
            or product["kind"] != "CHECKPOINT"
            or not isinstance(files, dict)
            or not files
            or (changes == 0) != (route == "constant-sheet status")
        ):
            raise ValueError("invalid checkpoint evidence")
        required = {
            "run": {"run/RUN.json", "run/PREPARED.json"},
            "prepare": {"continuation/RUN.json", "continuation/PREPARED.json"},
            "fibres": {"continuation/RUN.json", "continuation/FIBRES.json"},
            "field": {"continuation/RUN.json", "continuation/FIELD.json"},
            "prepared build": {"field/CHECKPOINT.json"},
            "prepared resume": {"split/CHECKPOINT.json"},
            "constant-sheet status": {
                "STATUS.json",
                "LATEST.json",
                "batch-000010-test/stdout.log",
            },
        }
        if route in required:
            if required[route] != files.keys():
                raise ValueError("unexpected checkpoint inventory")
        else:
            suffix = {"mesh": ".obj", "flatten": ".npz", "assemble": "work.sqlite"}[
                route
            ]
            if any(
                not key.startswith("continuation/surfaces/")
                or ".." in Path(key).parts
                or not key.endswith(suffix)
                for key in files
            ):
                raise ValueError("invalid checkpoint path")
        if workspace is not None:
            # The next stage updates its journal and the renderer updates
            # the chart database. Other checkpoint members stay immutable.
            for key, digest in files.items():
                if (
                    Path(key).name not in {"RUN.json", "work.sqlite"}
                    and sha(workspace / key) != digest
                ):
                    raise ValueError("changed checkpoint member")
    elif (
        state in INTERMEDIATE.values()
        or "checkpoint_sha256" in product
        or product["kind"] != ("FILE_CHANGE" if changes else "RESPONSE")
    ):
        raise ValueError("invalid product observation")
    if route in ("render", "resume") and (state != "COMPLETE" or not changes):
        raise ValueError("missing completed render")
    for digest in (
        row["stdout_sha256"],
        product["response_sha256"],
        product["changes_sha256"],
        *files.values(),
    ):
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or bytes.fromhex(digest).hex() != digest
        ):
            raise ValueError("missing product digest")


def accept_group(suite, name, root):
    # Only read the private, new scratch root for this run. A group has no
    # profile result and cannot serve as a campaign or as a retry cache.
    path = root / f"{name}.json"
    record = read(path)
    rows = record.pop("rows")
    errors = record.pop("errors")
    if record != provenance(suite, name, root) or name in suite.groups:
        raise ValueError("inconsistent group provenance")
    if not rows and not errors:
        raise ValueError("empty group")
    checks = read(ROOT / "records/operation-checks.json")
    targets = {**suite.rows, SURFACE: suite.extension}
    staged = {}
    for row in rows:
        route = row["host_path"]
        target = targets[route]
        if (
            route in staged
            or target["status"] != "NOT_RUN"
            or row["operation_id"] != target["operation_id"]
            or row["status"] not in {"PASS", "FAIL"}
        ):
            raise ValueError("unexpected group operation")
        if row["status"] == "PASS":
            validate_observation(row, root / name)
        staged[route] = {**row, "group": name, "check": checks[row["operation_id"]]}
    receipt = {"record_sha256": sha(path), **record["inventory"]}
    suite.errors.extend(errors)
    for route, row in staged.items():
        targets[route].update(row)
    suite.groups[name] = receipt
    print("GROUP", name, json.dumps(receipt), flush=True)


def isolated_group(suite, group, root):
    try:
        process = multiprocessing.get_context("spawn").Process(
            target=run_group, args=(group, root)
        )
        process.start()
        process.join()
        if process.exitcode != 0:
            raise ChildProcessError("group worker failed")
        accept_group(suite, group.__name__, root)
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - continue independent groups
        suite.record_error(group.__name__, exc)


def execute(profile, *, isolate_groups=False):
    suite = Replay()
    blocked = {}
    try:
        suite.identity = installed()
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from tools.qualification.operation_research import BLOCKERS, GROUPS

        blocked.update(BLOCKERS)
        groups = [*BASE, *GROUPS]
        if "SPREZZATURA_WINDING_MODEL" in os.environ:
            groups.append(scroll_surface)
        else:
            blocked[SURFACE] = (
                "Requires the pinned Atlas checkpoint in SPREZZATURA_WINDING_MODEL."
            )
        if os.environ.get("SPREZZATURA_QUAL_MODEL"):
            groups.append(checkpoint)
        else:
            blocked["models"] = (
                "Requires a pinned Qual V2 checkpoint in SPREZZATURA_QUAL_MODEL."
            )
        if (
            "SPREZZATURA_CHECKPOINT_APP" in os.environ
            or "SPREZZATURA_CHECKPOINT_RECIPE" in os.environ
        ):
            groups.append(historical)
        else:
            for operation in ("constant-sheet flatten", "constant-sheet import-native"):
                blocked[operation] = (
                    "Requires a pinned 2f89bfc9 launcher in SPREZZATURA_CHECKPOINT_APP and an enforced cgroup v2 memory and swap limit."
                )
        with tempfile.TemporaryDirectory(prefix="host-operation-") as tmp:
            root = Path(tmp).resolve(strict=True)
            for group in groups:
                if isolate_groups:
                    isolated_group(suite, group, root)
                else:
                    suite.exercise(group, root)
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - preserve setup failures in the mandatory report
        suite.record_error("setup", exc)
    return suite.report(profile, blocked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("all", "cpu"), default="all")
    parser.add_argument(
        "--isolate-groups",
        action="store_true",
        help="Run groups in fresh processes and rehash their workspaces.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x") as out:
        result = execute(args.profile, isolate_groups=args.isolate_groups)
        json.dump(result, out, allow_nan=False, indent=2, sort_keys=True)
        out.write("\n")
    for row in [*result["operations"], *result["extensions"]]:
        if row["status"] != "PASS":
            print(
                row["status"],
                row["host_path"],
                row["reason"],
                row.get("cause", ""),
                file=sys.stderr,
            )
    print(json.dumps(result["counts"]))
    return 0 if result["profile_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
