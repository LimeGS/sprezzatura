"""Independent equations for partial checkpoints and declared provider objectives."""

import json

import numpy as np
import pytest

import block_solver
from constraint_templates import StencilConstraints
from field_store import BlockStore

SHAPE = (1, 1, 8)
ORDER = [(0, 0, 0), (0, 0, 2)]


def _case(*, partial=True, constraints=None, kernel="eager"):
    # Owned nodes 0,1,4,5. The other four are never stored.
    fixed = np.full(SHAPE, np.nan)
    fixed.flat[[0, 2, 3, 6, 7]] = [0.25, 1.25, 1.75, 3.25, 3.75]
    gradient = np.zeros((*SHAPE, 3), "f4")
    gradient[..., 0] = 0.25
    weights = np.arange(1, 9, dtype="f4").reshape(SHAPE)

    def load(lo, hi):
        box = tuple(map(slice, lo, hi))
        return gradient[box], weights[box], np.ones(tuple(hi - lo), bool), {}

    return dict(
        shape=SHAPE,
        chunk=2,
        identity={"case": "owned and remote"},
        load_observations=load,
        origin_xyz=[0, 0, 0],
        spacing_xyz=[2, 3, 4],
        order=ORDER if partial else [(0, 0, i) for i in range(4)],
        partial_order=partial,
        fixed=lambda lo, hi: fixed[tuple(map(slice, lo, hi))],
        constraints=constraints,
        kernel=kernel,
        rtol=1e-9,
        sweeps=12,
        verify_final_residual=True,
    ), fixed


def _stencil():
    # Remote sample 7 is outside every crop. The group center is eliminated
    # across the three observations, including a row entirely outside the domain.
    return StencilConstraints(
        [[1, 7], [1, 1], [4, 4], [7, 7]],
        [[1, -1], [0.25, 0.75], [1, 0], [1, 0]],
        SHAPE,
        weights=[2, 1, 2, 4],
        targets=[-3, 0.75, 2.25, 3.75],
        groups=[-1, 5, 5, 5],
    )


class _Provider:
    def __init__(self, stencil):
        self.verification_stencil = stencil

    def __call__(self, lo, hi, read):
        return self.verification_stencil.restrict(lo, hi, read)

    def native(self, lo, hi, read):
        from sprezzatura.restrict import restrict

        return restrict(self.verification_stencil, lo, hi, read)


def _norm(x, with_rows):
    r = np.zeros(8)
    flux = np.arange(1.5, 8.5) * (0.5 - np.diff(x))
    r[:-1] -= flux
    r[1:] += flux
    if with_rows:
        r[1] += 2 * (-3 - (x[1] - x[7]))
        gaps = np.array([0.75, 2.25, 3.75]) - x[[1, 4, 7]]
        weights = np.array([1.0, 2.0, 4.0])
        r[[1, 4, 7]] += weights * (gaps - np.average(gaps, weights=weights))
    return np.linalg.norm(r[[1, 4, 5]])


@pytest.mark.parametrize("arithmetic", ["exact_binary_inputs", "outward_enclosure"])
@pytest.mark.parametrize("source", ["none", "static", "provider"])
def test_partial_residual_uses_the_owned_equations_only(tmp_path, monkeypatch, arithmetic, source):
    if arithmetic == "outward_enclosure":
        monkeypatch.setattr(block_solver, "_EXACT_VERIFY_NODES", 0)
    rows = None if source == "none" else _stencil()
    options, fixed = _case(constraints=_Provider(rows) if source == "provider" else rows)
    root = tmp_path / "run"
    result = block_solver.solve_blocks(root, **options)
    check = result["final_residual"]
    assert check["available"] and check["converged"]
    assert not result["global_converged"] and not result["physical_acceptance"]
    assert check["arithmetic"] == arithmetic and check["scope"] == "saved_owned_free_node_equations"
    assert check["anchors"] == 1 and check["checked_blocks"] == 2
    reference = _norm(np.nan_to_num(fixed.ravel()), rows is not None)
    assert check["reference_norm"] == pytest.approx(reference, abs=1e-12)
    manifest = json.loads((root / "CHECKPOINT.json").read_bytes())
    assert set(manifest["chunks"]) == {"0-0-0", "0-0-2"}
    # Perturb the saved value, keeping its declared anchor and exterior fixed.
    with BlockStore(root, SHAPE, 2, manifest["identity"], resume=True) as store:
        store.commit((0, 0, 0), np.array([[[0.25, 1.75]]]), manifest["progress"], np.ones((1, 1, 2), bool))
        x = store.read([0, 0, 0], SHAPE).ravel()
    x[[2, 3, 6, 7]] = fixed.ravel()[[2, 3, 6, 7]]
    expected = _norm(x, rows is not None)
    before = (root / "CHECKPOINT.json").read_bytes()
    reported = block_solver.solve_blocks(root, **options, resume=True)["final_residual"]
    assert not reported["converged"]
    assert reported["residual_norm"] == pytest.approx(expected)
    assert reported["relative_residual"] == pytest.approx(expected / reference)
    if arithmetic == "outward_enclosure":
        assert reported["residual_norm_upper"] >= expected
        assert reported["reference_norm_lower"] <= reference
    assert (root / "CHECKPOINT.json").read_bytes() == before


@pytest.mark.parametrize("bad", [2, 7])
def test_partial_requires_explicit_values_for_halo_and_remote_rows(tmp_path, bad):
    options, fixed = _case(constraints=_stencil())
    fixed.flat[bad] = np.nan
    report = block_solver.solve_blocks(tmp_path / "run", **options)
    assert not report["global_converged"]
    assert report["final_residual"]["status"] == "missing_exterior_values"
    assert not report["final_residual"]["available"]


def test_single_partial_block_requires_a_halo_to_check_cut_edges(tmp_path):
    options, _ = _case()
    options.update(halo=0, order=ORDER[:1])
    result = block_solver.solve_blocks(tmp_path / "missing", **options)
    assert not result["global_converged"]
    assert not result["final_residual"]["available"]


def test_fused_partial_ignores_unrelated_and_inactive_remote_rows(tmp_path):
    # Node 7 appears only in an inactive row and a disjoint exterior group.
    rows = StencilConstraints(
        [[1], [7], [7], [6]],
        [[1], [1], [1], [1]],
        SHAPE,
        weights=[1, 0, 1, 1],
        groups=[4, 4, 9, 9],
        targets=[0.75, 0, 0, 0],
    )
    options, fixed = _case(constraints=rows, kernel="fused")
    fixed.flat[7] = np.nan
    report = block_solver.solve_blocks(tmp_path / "fused", **options)
    assert report["final_residual"]["converged"] and not report["global_converged"]


def test_verification_reloads_cached_remote_fixed_values(tmp_path):
    options, fixed = _case(constraints=_stencil())

    def change(event):
        if event.sweep == options["sweeps"]:
            fixed.flat[7] += 10
        return False

    with pytest.raises(ValueError, match="observation source changed"):
        block_solver.solve_blocks(tmp_path / "stale", **options, on_sweep=change)


def test_exterior_anchor_must_match_across_halo_and_remote_reads(tmp_path):
    options, fixed = _case()

    def inconsistent(lo, hi):
        values = fixed[tuple(map(slice, lo, hi))].copy()
        if lo[2] == 2 and hi[2] == 4:
            values.flat[0] += 10
        return values

    options["fixed"] = inconsistent
    with pytest.raises(ValueError, match="inconsistent exterior fixed values"):
        block_solver.solve_blocks(tmp_path / "inconsistent", **options)


def test_partial_stored_anchor_error_prevents_convergence_even_without_free_nodes(tmp_path):
    options, fixed = _case()
    fixed.fill(2)
    root = tmp_path / "anchor"
    block_solver.solve_blocks(root, **options)
    manifest = json.loads((root / "CHECKPOINT.json").read_bytes())
    with BlockStore(root, SHAPE, 2, manifest["identity"], resume=True) as store:
        store.commit((0, 0, 0), np.array([[[3.0, 2.0]]]), manifest["progress"], np.ones((1, 1, 2), bool))
    check = block_solver.solve_blocks(root, **options, resume=True)["final_residual"]
    assert check["residual_norm"] == 0 and check["zero_reference"]
    assert check["max_anchor_error"] == 1 and check["anchors"] == 4 and not check["converged"]


def test_declared_provider_must_agree_on_the_gauge_before_checkpoint(tmp_path):
    provider = _Provider(StencilConstraints([[1]], [[1]], SHAPE, targets=[42]))
    provider.anchors_constant = False
    options, _ = _case(partial=False, constraints=provider)
    options["fixed"] = None
    root = tmp_path / "gauge"
    with pytest.raises(ValueError, match="gauge differs from the verification stencil"):
        block_solver.solve_blocks(root, **options)
    assert not root.exists()


@pytest.mark.parametrize("kind", ["bound", "provider"])
def test_full_domain_declared_provider_matches_static_and_binds_identity(tmp_path, kind):
    rows = _stencil()
    options, _ = _case(partial=False, constraints=rows)
    expected = block_solver.solve_blocks(tmp_path / "static", **options)
    options["constraints"] = rows.restrict if kind == "bound" else _Provider(rows)
    root = tmp_path / "provider"
    result = block_solver.solve_blocks(root, **options)
    assert result["global_converged"] and result["final_residual"] == expected["final_residual"]
    checkpoint = (root / "CHECKPOINT.json").read_bytes()
    options["constraints"] = _Provider(StencilConstraints([[1]], [[1]], SHAPE))
    with pytest.raises(ValueError, match="identity"):
        block_solver.solve_blocks(root, **options, resume=True)
    assert (root / "CHECKPOINT.json").read_bytes() == checkpoint


@pytest.mark.parametrize("bad", ["matrix", "target", "weight", "group", "missing", "source"])
def test_callback_cannot_change_its_declared_objective_at_verification(tmp_path, bad):
    class Changing(_Provider):
        changed = False

        def __call__(self, lo, hi, read):
            rows = super().__call__(lo, hi, read)
            if self.changed and rows is not None:
                if bad == "missing":
                    return None
                if bad == "source":
                    self.verification_stencil = StencilConstraints([[1]], [[1]], SHAPE)
                elif bad == "target":
                    return rows.with_targets(rows.targets + 1)
                else:
                    from field_constraints import QuadraticConstraints

                    rows = QuadraticConstraints(rows.matrix, rows.weights, rows.targets, rows.groups)
                    if bad == "matrix":
                        rows.matrix.data[0] *= 2
                    if bad == "weight":
                        rows.weights[0] *= 2
                    if bad == "group":
                        rows.groups[0] = 0
            return rows

    provider = Changing(_stencil())
    options, _ = _case(constraints=provider)
    root = tmp_path / "declared"
    block_solver.solve_blocks(root, **dict(options, verify_final_residual=False))
    before = (root / "CHECKPOINT.json").read_bytes()
    provider.changed = True
    with pytest.raises(ValueError, match="verification stencil"):
        block_solver.solve_blocks(root, **options, resume=True)
    assert (root / "CHECKPOINT.json").read_bytes() == before
    status = json.loads((root / "STATUS.json").read_bytes())
    assert status["status"] == "FAILED" and not status["global_converged"]


def test_verify_bypasses_warm_cache_on_modified_durable_bytes(tmp_path):
    options, _ = _case()
    root = tmp_path / "tampered"

    def change(event):
        if event.sweep == options["sweeps"]:
            path = root / event.snapshot.manifest["chunks"]["0-0-0"]["path"]
            contents = bytearray(path.read_bytes())
            contents[-1] ^= 1
            path.write_bytes(contents)
        return False

    with pytest.raises(ValueError, match="hash differs"):
        block_solver.solve_blocks(root, **options, on_sweep=change, cache_bytes=1 << 20)


def test_missing_owned_chunk_never_counts_as_a_decoded_zero(tmp_path):
    options, _ = _case()
    root = tmp_path / "inventory"
    block_solver.solve_blocks(root, **dict(options, verify_final_residual=False))
    path = root / "CHECKPOINT.json"
    manifest = json.loads(path.read_bytes())
    del manifest["chunks"]["0-0-2"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="owned cores"):
        block_solver.solve_blocks(root, **options, resume=True)


def test_provider_rejects_fractional_bounds_before_restriction():
    from field_block_verification import _check_provider

    witness = _stencil()
    provider = _Provider(witness)
    with pytest.raises(TypeError):
        _check_provider(provider, witness, np.array([0, 0, 0.5]), np.array(SHAPE), np.zeros, None, False)
