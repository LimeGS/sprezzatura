"""Independent dense and restart checks for the bounded C++20 Qual path."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from winding_field import bounded_qual as q
from winding_field import qual_native as native


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    requested = os.environ.get("WF_QUAL_LIBRARY")
    if requested is not None:
        return Path(requested).resolve(strict=True)
    build = tmp_path_factory.mktemp("native-qual")
    path = build / "qual.so"
    source = Path(native.__file__).parent / "native" / "qual_spline.cpp"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++20",
            "-O2",
            "-fPIC",
            "-shared",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            str(source),
            "-o",
            str(path),
        ],
        check=True,
    )
    return path


@pytest.fixture(scope="module")
def engine(library):
    return native.QualNative(library)


def paged(a):
    def load(lo, hi):
        return a[tuple(slice(i, j) for i, j in zip(lo, hi))]

    return q.PagedField(a.shape, a.dtype, load, chunk=8, cache_bytes=1024 * a.itemsize)


def test_tensor_and_seed_priorities_are_exact(engine):
    from avf_spline_generator import core, prepare

    # The first block exposes a one-count error when the right corner of
    # the uint8 interpolation is promoted before its product is rounded.
    rng = np.random.default_rng(12)
    for shape in [(20, 20, 20), (17, 21, 24)]:
        block = rng.integers(0, 256, (2, *shape), dtype="u1")
        for inner in [(slice(None),) * 3, (slice(2, 15), slice(3, 17), slice(4, 18))]:
            expected = prepare.tensor_axes(block, inner)
            actual = engine.tensor_axes(block, inner)
            np.testing.assert_array_equal(actual, expected)
        presence = np.minimum(block[0].astype("u2") + block[1], 255).astype("u1")
        presence[block[0] < block[1]] = 0
        axes = prepare.tensor_axes(block, (slice(None),) * 3)
        dense = core.stage1_centrality_and_ridge(presence, *axes, 2)
        for actual, reference in zip(engine.ridges(presence, *axes), dense):
            np.testing.assert_array_equal(actual, reference)


def geometry(shape=(24, 24, 96)):
    rng = np.random.default_rng(71)
    return dict(
        centrality=rng.integers(9950, 10050, shape, dtype=np.uint16),
        presence=np.full(shape, 255, "u1"),
        nx=np.full(shape, 255, "u1"),
        ny=np.broadcast_to(
            (128 + 3 * np.sin(np.arange(shape[2]) * 0.06)).astype("u1"), shape
        ).copy(),
    )


def unaligned(shape, dtype):
    size = int(np.prod(shape)) * np.dtype(dtype).itemsize
    result = np.ndarray(shape, dtype=dtype, buffer=bytearray(size + 1), offset=1)
    assert result.flags.c_contiguous and not result.flags.aligned
    return result


def test_xyz_buffers_are_aligned_at_the_native_boundary(engine, monkeypatch):
    field = np.full((8, 8, 8), 128, "u1")
    for dtype, method, symbol, slot in (
        ("f4", lambda p: engine.fit(p, field), "wf_qual_fit", 2),
        ("f8", lambda p: engine.sample(field, p), "wf_qual_sample", 3),
    ):
        points = unaligned((4, 3), dtype)
        points[:, 0] = np.arange(4)
        expected = method(points.copy())
        kernel = getattr(engine.lib, symbol)

        def checked(*args):
            assert args[slot] % np.dtype(dtype).alignment == 0
            return kernel(*args)

        monkeypatch.setattr(engine.lib, symbol, checked)
        np.testing.assert_array_equal(method(points), expected)


@pytest.mark.parametrize("lo", [(), (2**32, 0, 0), (0.5, 0, 0), (1, 0, 0), (-1, 0, 0)])
def test_coverage_rejects_invalid_windows_before_writing(engine, lo):
    fields = geometry((8, 8, 8))
    output = np.zeros((3, 8, 8, 8), "u1")
    with pytest.raises(ValueError, match="coverage"):
        engine.mark(fields, lo, output, [[4, 4, 4]], [[1, 0, 0]])
    assert not output.any()


def test_rejects_invalid_borrowed_tiles_before_reading(engine):
    field = paged(np.full((10, 10, 10), 5, "f4"))
    point = [[8, 8, 8]]
    np.testing.assert_array_equal(engine.sample(field, point), [5])
    for tile in (
        np.zeros((2, 2, 1), "f4"),
        np.zeros((2, 2, 2), "u4"),
        np.zeros((2, 2, 2), "f4").T,
        unaligned((2, 2, 2), "f4"),
    ):
        # The cache may already hold an entry when native code requests it.
        field.cache[(1, 1, 1)] = tile
        with pytest.raises(ValueError, match="tile"):
            engine.sample(field, point)


def test_weak_tail_cannot_hide_the_tracing_limit(engine):
    shape = (4, 4, 24600)
    fields = geometry(shape)
    fields["ny"].fill(128)
    fields["centrality"].fill(0)
    # The final allowed step is weak. Untrimmed tracing would keep going.
    fields["presence"][:, :, 2 + 32768 * 3 // 4] = 75
    coverage = np.zeros((3, *shape), "u1")
    with pytest.raises(RuntimeError, match="capacity"):
        engine.trace((2, 2, 2), 2, fields, coverage)


@pytest.mark.parametrize("scenario", ["long", "low", "crossing", "split", "gap"])
def test_exact_trace_and_windowed_coverage(engine, scenario):
    from avf_spline_generator import core

    arrays = geometry()
    shape = arrays["presence"].shape
    seed = (12, 12, 10)
    score = 1 if scenario == "low" else 2
    coverage = np.zeros((3, *shape), "u1")
    if scenario == "gap":
        arrays["presence"][:, :, 55:] = 0
    if scenario == "crossing":
        coverage[:, *seed] = [1, 128, 255]
    if scenario == "split":
        rng = np.random.default_rng(7)
        arrays["centrality"] = rng.integers(5000, 30000, shape, dtype="u2")
        arrays["ny"] = rng.integers(111, 145, shape, dtype="u1")
        arrays["nx"] = rng.integers(247, 256, shape, dtype="u1")
    fields = {key: paged(a) for key, a in arrays.items()}
    actual = q.trace_one(seed, score, fields, [paged(a) for a in coverage.copy()], engine=engine)
    points = np.empty((131075, 3), "f4")
    tangents = np.empty_like(points)
    offsets = np.zeros(65538, "i8")
    _, count = core.trace_seed_range(
        *arrays.values(),
        *(np.array([v], "i4") for v in seed),
        *coverage,
        points,
        tangents,
        offsets,
        0,
        0,
        0,
        1,
        min_raw_len=7.5,
        step_size=0.75,
        max_low_steps=3,
        core_r=2.05,
        n_pass1=score - 1,
    )
    assert count == len(actual) == (2 if scenario == "split" else 1)
    for i, (p, t) in enumerate(actual):
        span = slice(offsets[i], offsets[i + 1])
        np.testing.assert_array_equal(p, points[span])
        np.testing.assert_array_equal(t, tangents[span])
    replay = q.CoverageReplay(shape, fields, lambda lo, hi: iter(actual), engine=engine)
    lo = np.array([4, 4, 3])
    hi = np.array([22, 22, 96])
    expected = np.zeros_like(coverage)
    for p, t in actual:
        core.mark_curve_coverage(*expected, *arrays.values(), p, t, len(p), 2.05)
    np.testing.assert_array_equal(replay.replay(lo, hi), expected[:, 4:22, 4:22, 3:])
    assert all(f.resident_bytes <= f.limit for f in fields.values())


def test_sampling_and_family_gated_fitting(engine):
    from avf_spline_generator.tracing import pack, finish

    shape = (24, 24, 48)
    x = np.linspace(3, 42, 60, dtype="f4")
    curve = np.column_stack((x, 8 + 2 * np.sin(x * 0.7), 10 + np.cos(x * 0.25))).astype("f4")
    curves = [curve, curve + np.array([0, 6, 0], "f4")]
    rng = np.random.default_rng(101)
    presence = rng.integers(30, 256, shape, dtype="u1")
    probabilities = rng.random(shape, dtype="f4")
    xyz = np.r_[curve, [[-1.0, 20.0, 8.0], [48.1, 23.0, 23.0]]]
    for a in [presence, probabilities]:
        np.testing.assert_array_equal(engine.sample(paged(a), xyz), q.sample_field(a, xyz))

    class Reader:
        def sample(self, xyz):
            x = xyz[:, 0] / 2 - 0.25
            valid = (x < 18) | (x > 23)
            return np.column_stack([255 * valid, 255 * ~valid]).astype("f4")

    tracing = [np.full(shape, 255, "u1"), np.zeros(shape, "u1")]
    expected = finish(*pack(curves), tracing, presence, 1, Reader())
    actual = q.finish_curves(
        curves, list(map(paged, tracing)), paged(presence), 1, Reader(), engine=engine
    )
    assert len(expected[1]) == 5
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)


def test_resume_replays_committed_seed_and_propagates_tile_errors(engine, tmp_path):
    from winding_field.bounded_journal import CurveJournal

    shape = (16, 16, 64)
    arrays = geometry(shape)
    arrays["centrality"].fill(10000)
    arrays["ny"].fill(128)
    fields = {k: paged(a) for k, a in arrays.items()}
    seeds = [(0, (8, 8, 10), 2), (1, (8, 8, 50), 2)]
    db = tmp_path / "raw.sqlite"
    with CurveJournal(db, {}, quota_bytes=1 << 20) as journal:
        stop = lambda: journal.next_seed(1) == 1
        assert q.trace_seeds(seeds, 1, fields, journal, engine=engine, stop=stop) == "PAUSED"
    with CurveJournal(db, {}, quota_bytes=1 << 20) as journal:

        def failed(lo, hi):
            raise OSError("loader failure")

        bad = dict(fields, nx=q.PagedField(shape, np.uint8, failed))
        with pytest.raises(OSError, match="loader failure"):
            q.trace_seeds(seeds, 1, bad, journal, engine=engine)
        assert journal.next_seed(1) == 1
        assert q.trace_seeds(seeds, 1, fields, journal, engine=engine) == "COMPLETE"
        assert journal.next_seed(1) == 2
        assert len(list(journal.curves(1, [0] * 3, shape))) == 1


def test_library_identity_and_no_implicit_fallback(library, monkeypatch):
    from winding_field.workflow import stage_dependencies

    config = dict(bounded_preparation=True, prediction="qual-v2")
    monkeypatch.setenv("WF_QUAL_LIBRARY", str(library))
    record = stage_dependencies("fibres", config)
    assert (
        record["native_qual"]["library_sha256"] == hashlib.sha256(library.read_bytes()).hexdigest()
    )
    assert "avf-spline-generator" not in record and "numba" not in record
    monkeypatch.setenv("WF_QUAL_LIBRARY", str(library.parent / "missing.so"))
    assert stage_dependencies("fibres", dict(config, fibres="given.afv")) == {}
    with pytest.raises(FileNotFoundError):
        stage_dependencies("fibres", config)


def test_native_trace_without_generator_or_numba(library):
    code = """
import sys
sys.modules.update(numba=None, avf_spline_generator=None, scipy=None)
import numpy as np
from winding_field import bounded_qual as q, qual_native
engine = qual_native.configured()
shape = (16, 16, 48)
def read(a,b):
    result = np.zeros((2, *tuple(b-a)), dtype="f4")
    result[0, 6:10, 6:10, :] = 1
    return result
fields = q.QualFields(shape, read, engine=engine).family(1)
assert fields["centrality"][4,4,10] > 0
coverage = np.zeros((3,8,8,24), dtype="u1")
raw = q.trace_one((4,4,10),2,fields,coverage,engine=engine)
assert len(raw) == 1
class Reader:
    def sample(self,xyz):
        return np.tile([255,0], (len(xyz),1))
tracing = [np.full((8,8,24), v, "u1") for v in (255,0)]
fitted, offsets = q.finish_curves([raw[0][0]],tracing,fields["presence"],1,Reader(),engine=engine)
assert offsets[-1] == len(fitted) > 2
"""
    env = dict(os.environ, WF_QUAL_LIBRARY=str(library))
    command = [sys.executable, "-I"] if sys.flags.isolated else [sys.executable]
    subprocess.run([*command, "-c", code], check=True, env=env)


def test_replaced_library_requires_a_fresh_process(library, tmp_path):
    path = tmp_path / "lib.so"
    path.write_bytes(library.read_bytes())
    engine = native.QualNative(path)
    assert engine.sha256 == hashlib.sha256(library.read_bytes()).hexdigest()
    replacement = tmp_path / "replacement.so"
    replacement.write_bytes(b"wrong generation")
    replacement.replace(path)
    with pytest.raises(RuntimeError, match="changed"):
        native.QualNative(path)


def test_randomized_noise_and_fitted_shape_parity(engine):
    from avf_spline_generator import core

    rng = np.random.default_rng(812)
    shape = (18, 18, 56)
    seed = (9, 9, 33)
    points = np.empty((131075, 3), "f4")
    directions = np.empty_like(points)
    offsets = np.zeros(65538, "i8")
    for _ in range(128):
        fields = {
            "centrality": rng.integers(5000, 20000, shape, dtype="u2"),
            "presence": rng.integers(50, 255, shape, dtype="u1"),
            "nx": rng.integers(240, 256, shape, dtype="u1"),
            "ny": rng.integers(110, 145, shape, dtype="u1"),
        }
        coverage = np.zeros((3, *shape), "u1")
        raw = engine.trace(seed, 2, fields, coverage)
        _, count = core.trace_seed_range(
            *fields.values(),
            *(np.array([v], "i4") for v in seed),
            *coverage,
            points,
            directions,
            offsets,
            0,
            0,
            0,
            1,
            min_raw_len=7.5,
            step_size=0.75,
            max_low_steps=3,
            core_r=2.05,
            n_pass1=1,
        )
        assert len(raw) == count
        marked = np.zeros_like(coverage)
        for i, (p, t) in enumerate(raw):
            segment = slice(offsets[i], offsets[i + 1])
            np.testing.assert_array_equal(p, points[segment])
            np.testing.assert_array_equal(t, directions[segment])
            engine.mark(fields, (0, 0, 0), marked, p, t)
        np.testing.assert_array_equal(marked, coverage)
    x = np.linspace(3, 42, 60, dtype="f4")
    for _ in range(64):
        p = np.column_stack((x, 8 + 2 * np.sin(x * 0.7), 10 + np.cos(x * 0.25))).astype("f4")
        p += rng.normal(size=p.shape) * 0.45
        presence = rng.integers(30, 256, shape, dtype="u1")
        span = np.array([0, len(p)], "i8")
        controls, counts = core.fit_and_resample_splines(
            p, span, presence, min_final_len=0.0, target_step=0.8, smooth_iters=10, max_dev=0.3
        )
        expected, _ = core.evaluate_catmull_rom_splines(
            controls, span, np.array([0], "i8"), np.r_[0, counts], shape=shape
        )
        np.testing.assert_array_equal(engine.fit(p, presence), expected)


@pytest.mark.parametrize("factor", [2, 4])
def test_native_probabilities_and_axes_follow_bounded_windows(engine, factor):
    from avf_spline_generator.prepare import tensor_axes

    rng = np.random.default_rng(403)
    shape = tuple(factor * n for n in (7, 9, 11))
    probabilities = rng.random((2, *shape), dtype="f4")
    probabilities[1, :, :factor] = np.float32(0.5)
    probabilities[:, :factor] = 0
    probabilities[:, -factor:] = 1

    def read(lo, hi):
        return probabilities[:, *(slice(i, j) for i, j in zip(lo, hi))]

    reference = q.QualFields(shape, read, downsample=factor)
    native_fields = q.QualFields(shape, read, downsample=factor, engine=engine)
    low, high = np.zeros(3, int), np.array(reference.shape)
    full = reference.pooled(low, high)
    np.testing.assert_array_equal(native_fields.pooled(low, high), full)
    np.testing.assert_array_equal(
        native_fields.pooled(low + 1, high - 1), full[:, 1:-1, 1:-1, 1:-1]
    )
    np.testing.assert_array_equal(
        native_fields.axes(low + 1, high), tensor_axes(full, (slice(1, None),) * 3)
    )


def test_reflected_tensor_stencils_match_before_eigensolve(engine):
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(219)
    for shape in ((2, 3, 2), (7, 5, 8), (21, 14, 17)):
        block = rng.integers(0, 256, shape, dtype="u1")[:, ::-1]
        grad = np.gradient(gaussian_filter(block.astype("f4") / 255, 0.9))
        ids = np.arange(block.size, dtype="i4")[::-1]
        tensor = engine.tensors(block, ids)
        for i in range(3):
            for j in range(3):
                expected = gaussian_filter(grad[i] * grad[j], 1.5)
                np.testing.assert_array_equal(tensor[:, i, j], expected.ravel()[ids])


def test_native_tensor_ties_support_and_bounds(engine):
    from avf_spline_generator.prepare import tensor_axes

    full = (slice(None),) * 3
    for value in (0, 19, 20, 255):
        # Equal family support is vertical. Constant fields have a repeated
        # smallest eigenvalue, for which the selected LAPACK basis matters.
        block = np.full((2, 3, 7, 5), value, "u1")
        np.testing.assert_array_equal(engine.tensor_axes(block, full), tensor_axes(block, full))
    with pytest.raises(ValueError, match="invalid native"):
        engine.tensors(block[0], np.array([block[0].size], np.int32))
    with pytest.raises(ValueError, match="tensor window"):
        engine.tensor_axes(np.zeros((2, 129, 3, 2), "u1"), full)
    with pytest.raises(ValueError, match="probability windows"):
        engine.pool(np.ones((2, 3, 2, 5), "f4"), 2)


@pytest.mark.parametrize("value", [np.nan, -0.125, 1.125])
def test_reject_individually_invalid_native_probabilities(engine, value):
    probabilities = np.full((2, 4, 2, 6), 0.5, "f4")
    probabilities[-1, -1, -1, -1] = value
    with pytest.raises(ValueError, match="invalid native Qual"):
        engine.pool(probabilities, 2)


def test_diagonal_gradient_retains_reference_lapack_basis(engine):
    from avf_spline_generator.prepare import tensor_axes

    # The gradient is constant away from the boundary. The repeated lowest
    # eigenvalue makes the selected 3-D basis observable in the packed bytes.
    block = np.zeros((2, 32, 32, 32), dtype="u1")
    block[0] = np.indices(block.shape[1:]).sum(axis=0)
    full = (slice(None),) * 3
    np.testing.assert_array_equal(engine.tensor_axes(block, full), tensor_axes(block, full))
