import os

import numpy as np
import pytest
from scipy import sparse

from winding_field.flattening.slim_cuda import Backend, prepare


def test_direct_triangle_assembly_matches_weighted_arap_system():
    r, c = np.mgrid[:7, :9]
    v = np.stack((c, r, 0.2 * np.sin(c) * np.cos(r)), axis=-1).reshape(-1, 3)
    i = (r[:-1, :-1] * 9 + c[:-1, :-1]).ravel()
    f = np.concatenate((np.c_[i, i + 1, i + 9], np.c_[i + 1, i + 10, i + 9]))
    n = len(v)
    nf = len(f)
    seed = v[:, :2] * [1.3, 0.7]
    g, area, offsets, refs, rows, cols, csr, rhso, rhsr = prepare(v, f)
    g = g.reshape(nf, 3, 2)
    j = np.einsum("fvc,fvd->fcd", seed[f], g)
    u, s, vt = np.linalg.svd(j)
    rot = u @ vt
    weights = np.sqrt(1 + 1 / s + 1 / s**2 + 1 / s**3)
    w = (u * weights[:, None, :]) @ u.transpose(0, 2, 1)
    q = w @ w
    a = np.zeros((4 * nf, 2 * n))
    b = np.zeros(4 * nf)
    for t in range(nf):
        for out in range(2):
            for deriv in range(2):
                row = 4 * t + 2 * out + deriv
                b[row] = (w[t] @ rot[t])[out, deriv]
                for k in range(3):
                    for coord in range(2):
                        a[row, 2 * f[t, k] + coord] = w[t, out, coord] * g[t, k, deriv]
    mass = np.repeat(area, 4)
    expected = a.T @ (a * mass[:, None]) + np.eye(2 * n) * 1e-4
    expected_rhs = a.T @ (mass * b) + seed.ravel() * 1e-4
    values = []
    for k in range(len(cols)):
        value = 1e-4 if rows[k] == cols[k] else 0.0
        for ref in refs[offsets[k] : offsets[k + 1]]:
            if ref < 0:
                continue
            t, i, j = int(ref) // 9, (int(ref) % 9) // 3, int(ref) % 3
            value += area[t] * q[t, rows[k] % 2, cols[k] % 2] * (g[t, i] @ g[t, j])
        values.append(value)
    upper = sparse.csr_matrix((values, cols, csr), shape=(2 * n, 2 * n)).toarray()
    actual = upper + upper.T - np.diag(np.diag(upper))
    rhs = seed.ravel() * 1e-4
    wr = q @ rot
    for k in range(2 * n):
        for ref in rhsr[rhso[k // 2] : rhso[k // 2 + 1]]:
            t, i = int(ref) // 3, int(ref) % 3
            rhs[k] += area[t] * (wr[t, k % 2] @ g[t, i])
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(rhs, expected_rhs, atol=1e-12, rtol=1e-12)


@pytest.fixture
def cuda_runtime():
    if os.environ.get("WINDING_REQUIRE_CUDA") != "1":
        pytest.skip("set WINDING_REQUIRE_CUDA=1 on a CUDA host")
    from winding_field.flattening.slim_cuda import identity

    assert identity()["precision"] == "float64"


def test_resident_solve_matches_reference_and_preserves_inputs(cuda_runtime, tmp_path):
    from winding_field.flattening.flatboi import resolve_app_run, solve_batch

    r, c = np.mgrid[:7, :9]
    vertices = np.stack((c, r, 0.2 * np.sin(c) * np.cos(r)), axis=-1).reshape(-1, 3)
    i = (r[:-1, :-1] * 9 + c[:-1, :-1]).ravel()
    faces = np.concatenate((np.c_[i, i + 1, i + 9], np.c_[i + 1, i + 10, i + 9]))
    seed = vertices[:, :2] * [1.3, 0.7]
    arrays = [(vertices, faces, seed)]
    snapshots = [a.copy() for a in arrays[0]]
    cpu, reference = solve_batch(arrays, resolve_app_run(offline=True))
    gpu, receipt = solve_batch(arrays, Backend())
    repeated, again = solve_batch(arrays, Backend())
    assert receipt["steps"] == reference["steps"]
    assert receipt["converged"] == reference["converged"]
    assert receipt["energy_last"] == pytest.approx(reference["energy_last"], rel=1e-8)
    np.testing.assert_allclose(gpu[0], cpu[0], atol=1e-4, rtol=1e-7)
    np.testing.assert_array_equal(gpu[0], repeated[0])
    for a, b in zip(arrays[0], snapshots):
        np.testing.assert_array_equal(a, b)


def test_cuda_selection_is_part_of_native_export_identity(cuda_runtime, monkeypatch):
    from winding_field.native_pipeline import _settings
    from winding_field.flattening.flatboi import native_slim_app

    monkeypatch.setenv("WINDING_SLIM_BACKEND", "flatboi")
    original = _settings(dict(flattening_method="slim", flattening_scope="sheet"))
    monkeypatch.setenv("WINDING_SLIM_BACKEND", "cuda")
    accelerated = _settings(dict(flattening_method="slim", flattening_scope="sheet"))
    assert original["parameterizer"] != accelerated["parameterizer"]
    assert accelerated["parameterizer"]["recipe"] == "cuda-resident-fp64-v1"
    assert isinstance(native_slim_app(None, accelerated["parameterizer"]["recipe"]), Backend)


def test_cuda_cancellation_releases_the_solve(cuda_runtime):
    from winding_field.flattening.slim_cuda import solve

    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.1]])
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    seed = vertices[:, :2].copy()
    calls = 0

    def cancelled():
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("cancelled test solve")

    with pytest.raises(RuntimeError, match="cancelled test solve"):
        solve(vertices, faces, seed, check=cancelled)
    result = solve(vertices, faces, seed)
    assert np.isfinite(result["uv"]).all()


def test_disconnected_chart_batch_matches_reference(cuda_runtime):
    from winding_field.flattening.flatboi import resolve_app_run, solve_batch

    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.1]])
    faces = np.array([[0, 1, 2]])
    charts = [
        (vertices, faces, vertices[:, :2] * [1.2, 0.8]),
        (vertices * 2, faces, vertices[:, :2] * [1.7, 2.3]),
    ]
    expected, reference = solve_batch(charts, resolve_app_run(offline=True))
    actual, receipt = solve_batch(charts, Backend())
    assert receipt["steps"] == reference["steps"]
    assert receipt["charts"] == 2
    assert receipt["energy_last"] == pytest.approx(reference["energy_last"], rel=1e-8)
    for cpu, gpu in zip(expected, actual):
        np.testing.assert_allclose(gpu, cpu, atol=1e-6, rtol=1e-7)


def test_new_sheet_and_chart_settings_choose_cuda(monkeypatch):
    from winding_field.flattening import flatboi, slim_cuda
    from winding_field.native_pipeline import _settings

    monkeypatch.delenv("WINDING_SLIM_BACKEND", raising=False)
    monkeypatch.setenv("WINDING_FLATBOI_APP_RUN", "/unused/cache")
    monkeypatch.setattr(
        slim_cuda, "identity", lambda: dict(backend="cuda-resident", recipe=slim_cuda.RECIPE)
    )
    for scope in ("sheet", "charts"):
        settings = _settings(dict(flattening_method="slim", flattening_scope=scope))
        parameterizer = settings["parameterizer"]
        assert parameterizer["solver"] == "cuda-slim"
        assert parameterizer["backend"] == "cuda-resident"
        assert isinstance(flatboi.native_slim_app(None, parameterizer["recipe"]), Backend)
    monkeypatch.setenv("WINDING_SLIM_BACKEND", "flatboi")
    assert _settings(dict(flattening_method="slim"))["parameterizer"]["recipe"] == "historical"


def test_cuda_runtime_failure_does_not_launch_a_reference(monkeypatch):
    from winding_field.flattening import flatboi, slim_cuda
    from winding_field.native_pipeline import _settings

    monkeypatch.delenv("WINDING_SLIM_BACKEND", raising=False)

    def unavailable():
        raise ModuleNotFoundError("cupy")

    monkeypatch.setattr(slim_cuda, "identity", unavailable)
    monkeypatch.setattr(flatboi, "resolve_app_run", lambda *a, **kw: pytest.fail("CPU fallback"))
    with pytest.raises(RuntimeError, match="cuda-slim"):
        _settings(dict(flattening_method="slim"))


def test_matrix_slim_needs_an_explicit_reference_backend(monkeypatch, tmp_path, capsys):
    from winding_field.cli import main
    from winding_field.flattening import patches

    monkeypatch.delenv("WINDING_SLIM_BACKEND", raising=False)
    monkeypatch.setattr(patches, "check_flatboi", lambda *a, **kw: pytest.fail("CPU fallback"))
    assert (
        main(
            [
                "export-sheets",
                "--mesh-bundle",
                str(tmp_path / "unused"),
                "--source",
                "unused",
                "--flattening-solver",
                "slim",
                "--scope",
                "sheet",
                "--output-frame-id",
                "test",
                "--output-origin-xyz-um",
                "0",
                "0",
                "0",
                "--output-voxel-um",
                "1",
                "--output",
                str(tmp_path / "out"),
            ]
        )
        == 1
    )
    assert "WINDING_SLIM_BACKEND=flatboi" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_cuda_smoke_propagates_solver_failure(monkeypatch):
    from winding_field.flattening import flatboi

    def failed(*args, **kwargs):
        raise RuntimeError("cuDSS solve failed")

    monkeypatch.setattr(flatboi, "solve_batch", failed)
    with pytest.raises(RuntimeError, match="cuDSS solve failed"):
        flatboi.smoke_test(Backend())


def test_selected_backend_reaches_cuda_batch_without_appimage(monkeypatch):
    from winding_field import native_patches
    from winding_field.flattening import flatboi, slim_cuda

    monkeypatch.delenv("WINDING_SLIM_BACKEND", raising=False)
    monkeypatch.setattr(native_patches, "admit_memory", lambda *a, **kw: None)
    monkeypatch.setattr(flatboi, "resolve_app_run", lambda *a, **kw: pytest.fail("CPU fallback"))
    calls = []

    def solve(vertices, faces, seeds, **kw):
        calls.append(kw)
        return dict(
            uv=seeds, energies=[4.0], iterations=1, converged=True, setup_s=0.0, iteration_s=[]
        )

    monkeypatch.setattr(slim_cuda, "solve", solve)
    vertices = np.eye(3)
    faces = np.array([[0, 1, 2]])
    seed = vertices[:, :2].copy()
    outputs, receipt = flatboi.solve_batch(
        [(vertices, faces, seed)], flatboi.native_slim_app(None), iterations=2
    )
    assert calls[0]["iterations"] == 2
    assert receipt["backend"] == "cuda-resident" and receipt["precision"] == "float64"
    np.testing.assert_array_equal(outputs[0], seed)


def test_field_only_run_with_native_slim_never_probes_cuda(monkeypatch, tmp_path):
    from test_field_extension import _workflow_case
    from winding_field import workflow
    from winding_field.flattening import slim_cuda

    monkeypatch.delenv("WINDING_SLIM_BACKEND", raising=False)
    monkeypatch.setattr(slim_cuda, "identity", lambda: pytest.fail("unexpected GPU probe"))
    config = _workflow_case(tmp_path, "native", 1)
    config.update(surface_output="native", flattening_method="slim", reserve_bytes=0)
    result = workflow.run(config, until="field")
    assert "field" in result["stages"]


def test_mesh_only_can_resume_on_cuda_and_pins_runtime_before_flatten(monkeypatch, tmp_path):
    from test_native_runtime import field_case
    from winding_field import native_pipeline
    from winding_field.flattening import slim_cuda

    monkeypatch.delenv("WINDING_SLIM_BACKEND", raising=False)
    monkeypatch.setattr(slim_cuda, "identity", lambda: pytest.fail("unexpected GPU probe"))
    run, config = field_case(tmp_path, levels=(0.5,))
    config["flattening_method"] = "slim"
    assert native_pipeline.work(run, config, until="mesh")["reason"] == "STAGE_LIMIT"
    runtime = dict(backend="cuda-resident", recipe=slim_cuda.RECIPE, gpu="example GPU")
    monkeypatch.setattr(slim_cuda, "identity", lambda: runtime.copy())
    consumers = []

    def consume(reader, store, volume, settings, pitch, until, **kwargs):
        consumers.append(settings["parameterizer"])

    monkeypatch.setattr(native_pipeline, "_geometry_and_render", consume)
    assert native_pipeline.work(run, config, until="flatten")["until"] == "flatten"
    assert consumers[0]["gpu"] == "example GPU"
    runtime["gpu"] = "different GPU"
    with pytest.raises(ValueError, match="CUDA SLIM runtime changed"):
        native_pipeline.work(run, config, until="flatten")
    assert len(consumers) == 1


def test_cuda_device_loss_after_smoke_aborts_chart_work(monkeypatch):
    from winding_field import native_patches
    from winding_field.flattening import native_charts, slim_cuda

    monkeypatch.setattr(native_patches, "admit_memory", lambda *a, **kw: None)

    def lost_device(*args, **kwargs):
        raise RuntimeError("device lost")

    monkeypatch.setattr(slim_cuda, "solve", lost_device)
    vertices = np.eye(3)
    faces = np.array([[0, 1, 2]])
    item = (vertices, faces, vertices[:, :2].copy(), np.arange(1), np.arange(3), {})
    with pytest.raises(OSError, match="device lost"):
        native_charts._slim_batch([(0, item)], Backend())


def test_explicit_cuda_rejects_conflicting_historical_receipt(monkeypatch):
    from winding_field.flattening import flatboi

    monkeypatch.setenv("WINDING_SLIM_BACKEND", "cuda")
    monkeypatch.setattr(flatboi, "resolve_app_run", lambda *a, **kw: pytest.fail("CPU fallback"))
    with pytest.raises(ValueError, match="historical"):
        flatboi.native_slim_app(None, "historical")


def test_full_resume_checks_configuration_before_gpu(monkeypatch, tmp_path):
    from test_field_extension import _workflow_case
    from winding_field import workflow
    from winding_field.flattening import slim_cuda

    monkeypatch.delenv("WINDING_SLIM_BACKEND", raising=False)
    monkeypatch.setattr(slim_cuda, "identity", lambda: pytest.fail("premature GPU probe"))
    config = _workflow_case(tmp_path, "native", 1)
    config.update(surface_output="native", flattening_method="slim", reserve_bytes=0)
    workflow.run(config, until="prepare")
    with pytest.raises(ValueError, match="configuration changed"):
        workflow.run(dict(config, previews=True), resume=True)
