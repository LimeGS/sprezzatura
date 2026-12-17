"""Exercise the cached tiles with hand-computed native ownership and votes."""

import numpy as np
import pytest
import torch
from fiber9q.tracing.diag_blend import Mixer, _axis

_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _save(root, arrays):
    for name, array in zip(("v2", "b3_6000", "b3_10000"), arrays, strict=True):
        array.astype("<f4").tofile(root / f"{name}.tiles")
    # Qual is a comparator. A malformed cache there must have no effect.
    (root / "qual.tiles").write_bytes(b"unused")


def _mix(tmp, mixer, weights, method):
    tiles, volume = tmp / "blend.tiles", tmp / "blend.f32"
    assert mixer.write(weights, method, tiles, volume) is None
    return np.fromfile(tiles, "<f4").reshape(-1, 2, 8, 8, 8), np.fromfile(volume, "<f4")


def test_native_cube_sizes():
    assert _axis(225, 232, 12) == [(slice(15, 240), slice(0, 225))]
    assert _axis(450, 232, 12) == [
        (slice(12, 237), slice(0, 225)),
        (slice(19, 244), slice(225, 450)),
    ]


@pytest.mark.parametrize("device", _DEVICES)
def test_visit_order_overlap_and_halos(tmp_path, device):
    arrays = np.random.default_rng(81).random((3, 8, 2, 8, 8, 8), dtype=np.float32) / 2
    _save(tmp_path, arrays)
    mixer = Mixer(tmp_path, [9, 10, 11], device, side=8, halo=1)
    tiles, volume = _mix(tmp_path, mixer, (0.25, 0.5, 0.25), "prob")
    expected = (arrays[0] + 2 * arrays[1] + arrays[2]) / 4
    np.testing.assert_allclose(tiles, expected, atol=1e-7)
    # Core 6. Integer seams are 4, 5 and 5. Tile origins include the halo.
    z, y, x = np.indices((9, 10, 11))
    i, j, k = (z >= 4).astype(int), (y >= 5).astype(int), (x >= 5).astype(int)
    stitched = expected[
        4 * i + 2 * j + k, :, z + 1 - 3 * i, y + 1 - 4 * j, x + 1 - 5 * k
    ]
    np.testing.assert_allclose(
        volume.reshape(2, 9, 10, 11), stitched.transpose(3, 0, 1, 2), atol=1e-7
    )
    for name, array in zip(("v2", "b3_6000", "b3_10000"), arrays, strict=True):
        np.testing.assert_array_equal(
            np.fromfile(tmp_path / f"{name}.tiles", "<f4"), array.ravel()
        )


@pytest.mark.parametrize("device", _DEVICES)
def test_log_pool_and_cpp_truncation(tmp_path, device):
    arrays = np.zeros((3, 1, 2, 8, 8, 8))
    arrays[0, 0, :, 2:5, 2:5, 2:5] = np.array([0.25, 0.25])[:, None, None, None]
    arrays[2, 0, :, 2:5, 2:5, 2:5] = np.array([0.25, 0.5])[:, None, None, None]
    arrays[2, 0, 1, 0] = 1
    _save(tmp_path, arrays)
    mixer = Mixer(tmp_path, [3] * 3, device, side=8, halo=1)
    tiles, volume = _mix(tmp_path, mixer, (0.5, 0, 0.5), "logit")
    # (3 - 6) / 2 truncates to -1. The local indices are [2, 5).
    pool = np.sqrt([0.5 * 0.25, 0.25 * 0.25, 0.25 * 0.5])
    for p, channel in zip(pool[1:] / pool.sum(), volume.reshape(2, -1), strict=True):
        np.testing.assert_allclose(channel, p, atol=1e-7)
    assert (
        np.isfinite(tiles).all() and tiles.min() >= 0 and tiles.sum(1).max() <= 1.00001
    )


@pytest.mark.parametrize("device", _DEVICES)
def test_rank_uses_unique_voxels_and_probability_vote(tmp_path, device):
    a = np.arange(1, 8) / 10
    b = np.roll(a, -3) * 0.5
    arrays = np.full((3, 2, 2, 8, 8, 8), 0.11)
    # The non-owned samples have an unrelated distribution.
    for tile, span, source in [
        (0, slice(1, 4), slice(3)),
        (1, slice(3, 7), slice(3, 7)),
    ]:
        arrays[:, tile, :, 3, 3, span] = 0
        arrays[0, tile, 0, 3, 3, span] = a[source]
        arrays[1, tile, 1, 3, 3, span] = b[source]
    _save(tmp_path, arrays)
    mixer = Mixer(tmp_path, [1, 1, 7], device, side=8, halo=1)
    weights = (2 / 3, 1 / 3, 0)
    _, volume = _mix(tmp_path, mixer, weights, "rank")
    presence = np.array([2, 3, 4, 5, 4, 5, 6]) / 12
    vote = np.stack([2 * a, b]) / (2 * a + b)
    np.testing.assert_allclose(volume.reshape(2, 7), presence * vote, atol=2e-5)
    # Reuse the member CDFs with a different inverse scale.
    _, first = _mix(tmp_path, mixer, (1, 0, 0), "rank")
    np.testing.assert_allclose(first.reshape(2, 7)[0], a, atol=2e-5)
    assert (np.diff(first[:7]) > 0).all()
    np.testing.assert_array_equal(_mix(tmp_path, mixer, weights, "rank")[1], volume)


def test_reject_invalid_mixes(tmp_path):
    _save(tmp_path, np.zeros((3, 1, 2, 8, 8, 8)))
    mixer = Mixer(tmp_path, [4] * 3, "cpu", side=8, halo=1)
    for weights in (
        (1, 0),
        (1, 0, 0, 0),
        (0, 0, 0),
        (-1, 1, 1),
        (np.nan, 0, 1),
        (1, 0.1, 0),
    ):
        with pytest.raises(ValueError, match="weights"):
            _mix(tmp_path, mixer, weights, "prob")
    with pytest.raises(ValueError, match="method"):
        _mix(tmp_path, mixer, (1, 0, 0), "qual")
    with pytest.raises(ValueError, match="path"):
        mixer.write((1, 0, 0), "prob", tmp_path / "v2.tiles", tmp_path / "f32")
    tiles, volume = _mix(tmp_path, mixer, (0.3, 0.2, 0.5), "rank")
    assert not tiles.any() and not volume.any()
    (tmp_path / "b3_6000.tiles").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="size"):
        Mixer(tmp_path, [4] * 3, "cpu", side=8, halo=1)


@pytest.mark.parametrize("p", [np.nan, -0.01, np.inf, 0.6])
def test_reject_corrupt_halo(tmp_path, p):
    arrays = np.zeros((3, 1, 2, 8, 8, 8))
    arrays[2, 0, :, 0, 0, 0] = p
    _save(tmp_path, arrays)
    with pytest.raises(ValueError, match="probabilities"):
        Mixer(tmp_path, [4] * 3, "cpu", side=8, halo=1)
