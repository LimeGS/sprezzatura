"""Exercise optional SDK dispatch independently of a native installation or CUDA hardware."""

import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_block_solver import case, state

import block_solver
from block_solver import native_solver_identity, solve_blocks
from field_constraints import QuadraticConstraints

DIGEST = "a" * 64


@pytest.fixture
def sdk(monkeypatch, tmp_path):
    """The stand-in returns a recognizable proposal and records exactly what Core requested."""
    calls, probes = [], []

    def digest(device, *, probe):
        if probe:
            probes.append(device)
        return DIGEST

    def solve(target, weights, spacing, *, constraints, fixed, initial, device, dtype, preconditioner, rtol, maxiter):
        assert isinstance(target, np.ndarray) and isinstance(weights, np.ndarray)
        assert isinstance(constraints, QuadraticConstraints)
        assert weights.shape == initial.shape == fixed.shape == target.shape[:3]
        np.testing.assert_array_equal(spacing, [2, 3, 5])
        assert (dtype, preconditioner, rtol, maxiter) == ("float64", "jacobi", 1e-10, 1000)
        calls.append((device, initial.copy(), fixed.copy()))
        return np.where(np.isfinite(fixed), fixed, initial + 1.0), dict(
            backend="native",
            kernel="native-cpu-v1" if device == "cpu" else "native-cuda-v1",
            device=device,
            dtype=dtype,
            preconditioner=preconditioner,
            library_sha256=DIGEST,
            converged=True,
            reason="converged",
        )

    adapter = tmp_path / "field.py"
    adapter.write_bytes(b"# SDK adapter\n")
    module = SimpleNamespace(
        __file__=str(adapter), library_digest=digest, solve_field=solve, calls=calls, probes=probes
    )
    monkeypatch.setitem(sys.modules, "sprezzatura.field", module)
    monkeypatch.setattr(block_solver, "solve_field", lambda *a, **kw: pytest.fail("unexpected PyTorch solve"))
    return module


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(dtype="float32"), "float64"),
        (dict(preconditioner="amg"), "jacobi"),
        (dict(prepared_cache_bytes=1), "prepared_cache_bytes"),
        (dict(device="mps"), "device"),
        (dict(maxiter=1 << 64), "maxiter"),
        (dict(rtol=True), "rtol"),
        (dict(colours=8, checkpoint="sweep", local_devices=["cpu", "cuda:1"]), "all CPU or all CUDA"),
    ],
)
def test_invalid_native_settings_never_open_a_store(tmp_path, sdk, change, message):
    with pytest.raises(ValueError, match=message):
        solve_blocks(tmp_path / "run", kernel="native", **dict(case(tmp_path), **change))
    assert not (tmp_path / "run").exists()
    assert not sdk.calls and not sdk.probes


def test_native_dispatch_passes_live_values_and_pins_the_binary(tmp_path, sdk):
    options = case(tmp_path)
    source = options["load_observations"]

    def load(lo, hi):
        g, w, seen, receipts = source(lo, hi)
        return torch.from_numpy(g), torch.from_numpy(w), torch.from_numpy(seen), receipts

    options.update(kernel="native", load_observations=load)
    root = tmp_path / "run"
    result = solve_blocks(root, **options)
    checkpoint, field, support = state(root)
    adapter = tmp_path / "field.py"
    expected = dict(
        backend="native",
        kernel="native-cpu-v1",
        library_sha256=DIGEST,
        adapter_sha256=hashlib.sha256(adapter.read_bytes()).hexdigest(),
    )
    assert result["native_solver"] == checkpoint["identity"]["native_solver"] == expected
    assert checkpoint["identity"]["kernel"] == "native"
    assert checkpoint["progress"]["solver"]["scope"] == "pre_encoding_local_solve"
    assert result["solver_kernels"] == {"native-cpu-v1": 4}
    assert result["prepared_cache_stats"]["builds"] == 0
    assert sdk.probes == ["cpu"] and len(sdk.calls) == 4
    assert sdk.calls[0][2].flat[0] == 0.0 and sdk.calls[0][1].max() == 0.0
    assert sdk.calls[1][2][0, 0, 0] == 1.0  # Frozen halo of the next crop.
    assert sdk.calls[2][1].max() == 1.0
    assert support.all() and field.flat[0] == 0.0
    np.testing.assert_array_equal(field.ravel()[1:], 2.0)

    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    adapter.write_bytes(b"# Changed SDK adapter\n")
    with pytest.raises(ValueError, match="checkpoint identity"):
        solve_blocks(root, resume=True, **options)
    adapter.write_bytes(b"# SDK adapter\n")
    sdk.library_digest = lambda device, *, probe: "b" * 64
    for kernel in ("native", "eager", "fused"):
        with pytest.raises(ValueError, match="checkpoint identity"):
            solve_blocks(root, resume=True, **dict(options, kernel=kernel))
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


def test_colour_workers_use_the_probed_cuda_library(tmp_path, sdk):
    options = dict(case(tmp_path), kernel="native", colours=8, checkpoint="sweep", local_workers=2)
    root = tmp_path / "run"
    devices = ["cuda:3", "cuda", "cuda:0"]
    status = solve_blocks(root, local_devices=devices, **options)
    assert sdk.probes == ["cuda:3", "cuda:0"]
    assert sdk.calls[0][0] == "cuda:3" and {c[0] for c in sdk.calls} <= {"cuda:3", "cuda:0"}
    assert status["native_solver"] == native_solver_identity("cpu", devices)
    assert status["solver_kernels"] == {"native-cuda-v1": 4}
    assert solve_blocks(root, resume=True, local_devices=["cuda:2"], **options)["solver_kernels"] == {}
    with pytest.raises(ValueError, match="checkpoint identity"):
        solve_blocks(root, resume=True, local_devices=["cpu"], **options)


def test_secondary_device_failure_precedes_any_store_write(tmp_path, sdk):
    options = dict(case(tmp_path), kernel="native", colours=8, checkpoint="sweep", local_devices=["cuda", "cuda:1"])

    def digest(device, *, probe):
        if device == "cuda:1":
            raise RuntimeError("unavailable CUDA device")
        return DIGEST

    sdk.library_digest = digest
    with pytest.raises(RuntimeError, match="unavailable CUDA device"):
        solve_blocks(tmp_path / "run", **options)
    sdk.library_digest = lambda device, *, probe: DIGEST if device == "cuda:0" else "c" * 64
    with pytest.raises(ValueError, match="differs across"):
        solve_blocks(tmp_path / "run", **options)
    assert not (tmp_path / "run").exists() and not sdk.calls


def test_device_probe_waits_for_admission_and_rechecks_library(tmp_path, sdk):
    root = tmp_path / "run"
    options = dict(case(tmp_path), kernel="native", device="cuda")
    assert native_solver_identity("cuda", probe=False)["library_sha256"] == DIGEST
    assert not sdk.probes

    def admit():
        assert not sdk.probes and not sdk.calls
        sdk.library_digest = lambda device, *, probe: "b" * 64

    with pytest.raises(RuntimeError, match="identity changed during admission"):
        solve_blocks(root, admit=admit, **options)
    assert not sdk.calls and not state(root)[0]["chunks"]


@pytest.mark.parametrize("altered", [dict(kernel="eager"), dict(library_sha256="c" * 64), dict(device="cuda:0")])
def test_mismatched_native_receipt_never_commits_a_core(tmp_path, sdk, altered):
    solve = sdk.solve_field

    def mismatch(*args, **kwargs):
        result, info = solve(*args, **kwargs)
        return result, dict(info, **altered)

    sdk.solve_field = mismatch
    root = tmp_path / "run"
    with pytest.raises(RuntimeError, match="native solver receipt"):
        solve_blocks(root, kernel="native", **case(tmp_path))
    assert json.loads((root / "STATUS.json").read_bytes())["status"] == "FAILED"
    checkpoint, _, _ = state(root)
    assert not checkpoint["chunks"] and checkpoint["progress"]["next_block"] == 0
