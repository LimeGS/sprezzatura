"""Zarr v2 preview reader: bounded, chunk-aware and honest about missing data."""

from __future__ import annotations

import json
from pathlib import Path

import numcodecs
import numpy as np
import pytest
from studio_contracts import zarr2


def write_array(
    root: Path,
    data: np.ndarray,
    chunks: tuple[int, ...],
    level: str = "0",
    skip_chunks: set[tuple[int, ...]] | None = None,
) -> None:
    directory = root / level
    directory.mkdir(parents=True)
    (directory / ".zarray").write_text(
        json.dumps(
            {
                "zarr_format": 2,
                "shape": list(data.shape),
                "chunks": list(chunks),
                "dtype": data.dtype.str,
                "compressor": None,
                "filters": None,
                "fill_value": 0,
                "order": "C",
                "dimension_separator": ".",
            }
        )
    )
    for index in np.ndindex(*(int(np.ceil(size / chunk)) for size, chunk in zip(data.shape, chunks))):
        if skip_chunks and index in skip_chunks:
            continue
        start = tuple(i * c for i, c in zip(index, chunks))
        stop = tuple(min(s, c * (i + 1)) for s, c, i in zip(data.shape, chunks, index))
        chunk = data[tuple(slice(a, b) for a, b in zip(start, stop))]
        (directory / ".".join(str(part) for part in index)).write_bytes(chunk.tobytes(order="C"))


def test_region_read_is_exact_and_half_open(tmp_path):
    data = np.arange(4 * 5 * 6, dtype="<u2").reshape(4, 5, 6)
    write_array(tmp_path, data, (2, 2, 3))
    values, present = zarr2.read_region(tmp_path, (1, 1, 2), (3, 4, 5), level="0")
    assert values.dtype == np.dtype("<u2")
    assert np.array_equal(values, data[1:3, 1:4, 2:5])
    assert present.all()


def test_missing_chunks_stay_marked_instead_of_measuring_air(tmp_path):
    data = np.full((4, 4, 4), 7, dtype="<u2")
    write_array(tmp_path, data, (2, 2, 4), skip_chunks={(1, 1, 0)})
    values, present = zarr2.read_region(tmp_path, (0, 0, 0), (4, 4, 4))
    assert present[2:4, 2:4, :].sum() == 0
    assert not present[2:4, 2:4, :].any()
    assert present[0:2, 0:2, :].all()
    assert (values[2:4, 2:4, :] == 0).all()


@pytest.mark.parametrize("order", ["C", "F"])
def test_zstd_without_frame_content_size(tmp_path, order):
    data = np.arange(12, dtype="u1").reshape(3, 4)
    write_array(tmp_path, data[:2, :3], data.shape)
    path = tmp_path / "0/.zarray"
    meta = json.loads(path.read_bytes())
    meta.update(order=order, compressor={"id": "zstd"})
    path.write_text(json.dumps(meta))
    # RFC 8878: no content size, 1 KiB window, one last raw block of 12 bytes.
    key = tmp_path / "0/0.0"
    key.write_bytes(bytes.fromhex("28 b5 2f fd 00 00 61 00 00") + data.tobytes(order=order))
    actual, present = zarr2.read_region(tmp_path, (0, 0), (2, 3))
    assert present.all() and np.array_equal(actual, data[:2, :3])
    key.write_bytes(key.read_bytes() * 2)
    with pytest.raises(zarr2.ZarrError):
        zarr2.read_region(tmp_path, (0, 0), (2, 3))


@pytest.mark.parametrize("descriptor", ["<u1", ">u1", "u1", "|u1"])
def test_delta_byte_aliases(tmp_path, descriptor):
    data = np.array([[254, 1, 2], [3, 4, 5]], dtype="u1")
    write_array(tmp_path, data[:, :2], data.shape)
    path = tmp_path / "0/.zarray"
    meta = json.loads(path.read_bytes())
    meta["filters"] = [{"id": "delta", "dtype": descriptor, "astype": "u1"}]
    path.write_text(json.dumps(meta))
    (tmp_path / "0/0.0").write_bytes(numcodecs.Delta(dtype="u1").encode(data).tobytes())
    actual, present = zarr2.read_region(tmp_path, (0, 0), (2, 2))
    assert present.all() and np.array_equal(actual, data[:, :2])


@pytest.mark.parametrize("reverse", [True, False])
def test_reject_duplicate_filters(tmp_path, reverse):
    data = np.array([[1, 3], [7, 11]], dtype="u1")
    write_array(tmp_path, data, data.shape)
    path = tmp_path / "0/.zarray"
    fields = ['"filters":null', '"filters":[{"id":"delta","dtype":"|u1"}]']
    meta = json.loads(path.read_bytes())
    del meta["filters"]
    path.write_text(json.dumps(meta)[:-1] + "," + ",".join(reversed(fields) if reverse else fields) + "}")
    (tmp_path / "0/0.0").write_bytes(numcodecs.Delta(dtype="u1").encode(data).tobytes())
    with pytest.raises(zarr2.ZarrError, match="duplicate"):
        zarr2.read_region(tmp_path, (0, 0), (2, 2))


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999", "1e-999", "0." + "1" * 255])
def test_invalid_json_numbers(tmp_path, number):
    data = np.array([[1, 3], [7, 11]], dtype="<f8")
    write_array(tmp_path, data, data.shape)
    path = tmp_path / "0/.zarray"
    valid = json.dumps({**json.loads(path.read_bytes()), "fill_value": "NaN"})
    path.write_text(valid)
    assert np.array_equal(zarr2.read_region(tmp_path, (0, 0), data.shape)[0], data)
    path.write_text(valid.replace('"NaN"', number))
    with pytest.raises(zarr2.ZarrError, match="number"):
        zarr2.read_region(tmp_path, (0, 0), data.shape)


@pytest.mark.parametrize("key", ["zarr_format", "order", "filters", "compressor", "zarr.json"])
def test_required_v2_metadata(tmp_path, key):
    data = np.array([[1, 3], [7, 11]], dtype="u1")
    write_array(tmp_path, data, data.shape)
    path = tmp_path / "0/.zarray"
    meta = json.loads(path.read_bytes())
    codec = numcodecs.Delta(dtype="u1")
    meta["filters"] = [codec.get_config()]
    path.write_text(json.dumps(meta))
    (tmp_path / "0/0.0").write_bytes(codec.encode(data).tobytes())
    assert np.array_equal(zarr2.read_region(tmp_path, (0, 0), data.shape)[0], data)
    if key == "zarr.json":
        (path.parent / key).write_text("{}")
    else:
        del meta[key]
        path.write_text(json.dumps(meta))
    with pytest.raises(zarr2.ZarrError):
        zarr2.read_region(tmp_path, (0, 0), data.shape)


@pytest.mark.parametrize("dtype", ["<u8", ">i8"])
@pytest.mark.parametrize("delta", [False, True])
def test_precise_integer_preview(tmp_path, dtype, delta):
    data = np.array([[2**53, 2**53 + 2, 2**53 + 4]], dtype=dtype)
    write_array(tmp_path, data, data.shape)
    path = tmp_path / "0/.zarray"
    codec = numcodecs.Delta(dtype=dtype)
    if delta:
        meta = json.loads(path.read_bytes())
        meta["filters"] = [codec.get_config()]
        path.write_text(json.dumps(meta))
    chunk = tmp_path / "0/0.0"
    chunk.write_bytes((codec.encode(data) if delta else data).tobytes())
    assert np.array_equal(zarr2.read_region(tmp_path, (0, 0), data.shape)[0], data)
    data[0, 1] = 2**53 + 1
    chunk.write_bytes((codec.encode(data) if delta else data).tobytes())
    with pytest.raises(zarr2.ZarrError, match="precision"):
        zarr2.read_region(tmp_path, (0, 0), data.shape)


def test_invalid_chunk_parent_is_not_missing(tmp_path):
    write_array(tmp_path, np.ones((2, 2), dtype="u1"), (2, 2))
    path = tmp_path / "0/.zarray"
    path.write_text(json.dumps({**json.loads(path.read_bytes()), "dimension_separator": "/"}))
    (tmp_path / "0/0").write_bytes(b"invalid")
    with pytest.raises(zarr2.ZarrError):
        zarr2.read_region(tmp_path, (0, 0), (2, 2))


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("filters", [(), ("delta",), ("shuffle",), ("delta", "shuffle")])
def test_filtered_padded_edge(tmp_path, order, filters):
    data = (np.arange(24) * 2971).astype(">u2").reshape(2, 3, 4)
    write_array(tmp_path, data[:, :2, :3], data.shape)
    directory = tmp_path / "0"
    codecs = {"delta": numcodecs.Delta(dtype=data.dtype), "shuffle": numcodecs.Shuffle(elementsize=2)}
    chain = [codecs[name] for name in filters]
    compressor = numcodecs.Zlib()
    path = directory / ".zarray"
    meta = json.loads(path.read_bytes())
    meta.update(order=order, filters=[c.get_config() for c in chain], compressor=compressor.get_config())
    path.write_text(json.dumps(meta))
    raw = data.ravel(order=order)
    for codec in chain:
        raw = codec.encode(raw)
    key = directory / "0.0.0"
    key.write_bytes(compressor.encode(raw))
    values, present = zarr2.read_region(tmp_path, (0, 1, 1), (2, 2, 3))
    assert present.all() and np.array_equal(values, data[:, 1:2, 1:3])
    for size in (12, 23, 25):
        key.write_bytes(compressor.encode(bytes(size * 2)))
        with pytest.raises(zarr2.ZarrError):
            zarr2.read_region(tmp_path, (0, 0, 0), (2, 2, 3))
    key.unlink()
    _, present = zarr2.read_region(tmp_path, (0, 0, 0), (2, 2, 3))
    assert not present.any()


@pytest.mark.parametrize(
    "filters",
    [
        [{"id": "unknown"}],
        [{"id": "shuffle", "elementsize": 0}],
        [{"id": "delta", "dtype": "<i2"}],
        [{"id": "shuffle"}, {"id": "delta", "dtype": "<u2"}],
        [{"id": "shuffle"}] * 2,
    ],
)
def test_unsupported_filters_never_render(tmp_path, filters):
    write_array(tmp_path, np.ones((2, 2), dtype="<u2"), (2, 2))
    path = tmp_path / "0/.zarray"
    path.write_text(json.dumps({**json.loads(path.read_bytes()), "filters": filters}))
    with pytest.raises(zarr2.ZarrError):
        zarr2.read_region(tmp_path, (0, 0), (2, 2))


@pytest.mark.parametrize(
    "codec", [numcodecs.Zlib(), numcodecs.GZip(), numcodecs.Blosc(), numcodecs.LZ4(), numcodecs.Zstd()]
)
def test_compressor_requires_exact_chunk_size(tmp_path, codec):
    data = np.arange(8, dtype="<u2").reshape(2, 4)
    write_array(tmp_path, data, data.shape)
    path = tmp_path / "0/.zarray"
    path.write_text(json.dumps({**json.loads(path.read_bytes()), "compressor": codec.get_config()}))
    key = tmp_path / "0/0.0"
    encoded = codec.encode(data)
    key.write_bytes(encoded)
    assert np.array_equal(zarr2.read_region(tmp_path, (0, 0), data.shape)[0], data)
    for invalid in (encoded[:-1], codec.encode(bytes(15)), codec.encode(bytes(17)), codec.encode(bytes(4096))):
        key.write_bytes(invalid)
        with pytest.raises(zarr2.ZarrError):
            zarr2.read_region(tmp_path, (0, 0), data.shape)


def test_region_outside_shape_is_rejected(tmp_path):
    write_array(tmp_path, np.zeros((2, 2, 2), dtype="<u2"), (2, 2, 2))
    with pytest.raises(zarr2.ZarrError):
        zarr2.read_region(tmp_path, (0, 0, 0), (3, 2, 2))
    with pytest.raises(zarr2.ZarrError):
        zarr2.read_region(tmp_path, (1, 0, 0), (1, 2, 2))


def test_zarr_v3_metadata_is_refused(tmp_path):
    directory = tmp_path / "0"
    directory.mkdir(parents=True)
    (directory / ".zarray").write_text(json.dumps({"zarr_format": 3, "shape": [1, 1, 1], "chunks": [1, 1, 1]}))
    with pytest.raises(zarr2.ZarrError):
        zarr2.read_meta(directory)


def test_png_marks_missing_pixels_and_reports_budget(tmp_path):
    values = np.linspace(0, 100, 16, dtype=np.float32).reshape(4, 4)
    present = np.ones((4, 4), dtype=bool)
    present[0, 0] = False
    payload, stats = zarr2.plane_to_png(values, present)
    assert payload.startswith(b"\x89PNG\r\n\x1a\n")
    assert stats["missing"] is True
    assert stats["vmin"] <= stats["vmax"]


def test_levels_are_sorted_by_resolution(tmp_path):
    write_array(tmp_path, np.zeros((2, 2, 2), dtype="<u2"), (2, 2, 2), level="0")
    write_array(tmp_path, np.zeros((1, 1, 1), dtype="<u2"), (1, 1, 1), level="1")
    assert zarr2.levels(tmp_path) == ["0", "1"]


def test_zarr_v3_unsharded_and_levels(tmp_path):
    data = np.arange(2 * 4 * 4, dtype="<u2").reshape(2, 4, 4)
    level = tmp_path / "0"
    level.mkdir(parents=True)
    meta = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 4, 4],
        "data_type": "uint16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 2, 2]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "gzip", "configuration": {"level": 1}},
        ],
    }
    (level / "zarr.json").write_text(json.dumps(meta))
    import gzip

    for z in range(2):
        for y in range(2):
            for x in range(2):
                if (z, y, x) == (1, 1, 1):
                    continue
                chunk = data[z : z + 1, y * 2 : (y + 1) * 2, x * 2 : (x + 1) * 2]
                p = level / "c" / str(z) / str(y) / str(x)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(gzip.compress(chunk.tobytes()))
    assert zarr2.levels(tmp_path) == ["0"]
    values, present = zarr2.read_region(tmp_path, (0, 0, 0), (2, 4, 4), level="0")
    assert present[0].all()
    assert not present[1, 2:4, 2:4].any()
    assert np.array_equal(values[0], data[0])
    assert np.array_equal(values[1, 0:2, :], data[1, 0:2, :])


@pytest.mark.parametrize("index_location", ["end", "start"])
def test_zarr_v3_sharding_indexed(tmp_path, index_location):
    data = np.arange(2 * 4 * 4, dtype="uint8").reshape(2, 4, 4)
    level = tmp_path / "0"
    level.mkdir(parents=True)
    meta = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 4, 4],
        "data_type": "uint8",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 4, 4]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [1, 2, 2],
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "index_codecs": [
                        {"name": "bytes", "configuration": {"endian": "little"}},
                        {"name": "crc32c"},
                    ],
                    "index_location": index_location,
                },
            }
        ],
    }
    (level / "zarr.json").write_text(json.dumps(meta))
    entries = []
    payloads = []
    idx_bytes = 8 * 16 + 4
    cursor = idx_bytes if index_location == "start" else 0
    for z in range(2):
        for y in range(2):
            for x in range(2):
                if (z, y, x) == (0, 1, 1):
                    entries.append(((1 << 64) - 1, (1 << 64) - 1))
                else:
                    raw = data[z : z + 1, y * 2 : (y + 1) * 2, x * 2 : (x + 1) * 2].tobytes()
                    entries.append((cursor, len(raw)))
                    payloads.append(raw)
                    cursor += len(raw)
    idx_raw = b"".join(off.to_bytes(8, "little") + n.to_bytes(8, "little") for off, n in entries)
    idx_raw += zarr2._crc32c(idx_raw).to_bytes(4, "little")
    shard = (idx_raw + b"".join(payloads)) if index_location == "start" else (b"".join(payloads) + idx_raw)
    p = level / "c" / "0" / "0" / "0"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(shard)
    values, present = zarr2.read_region(tmp_path, (0, 0, 0), (2, 4, 4), level="0")
    assert not present[0, 2:4, 2:4].any()
    assert present[1].all()
    assert np.array_equal(values[1], data[1])
    assert np.array_equal(values[0, 0:2, :], data[0, 0:2, :])


def _write_v3_sharded_array(
    root: Path,
    data: np.ndarray,
    shard_shape: tuple[int, ...],
    inner_shape: tuple[int, ...],
    *,
    level: str = "0",
    index_location: str = "end",
    skip_shards: set[tuple[int, ...]] | None = None,
    skip_chunks: set[tuple[int, ...]] | None = None,
    corrupt_index_shards: set[tuple[int, ...]] | None = None,
    bad_bounds_chunks: dict[tuple[int, ...], tuple[int, int]] | None = None,
) -> None:
    directory = root / level
    directory.mkdir(parents=True, exist_ok=True)
    meta = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": list(data.shape),
        "data_type": "uint8",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": list(shard_shape)}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": list(inner_shape),
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "index_codecs": [
                        {"name": "bytes", "configuration": {"endian": "little"}},
                        {"name": "crc32c"},
                    ],
                    "index_location": index_location,
                },
            }
        ],
    }
    (directory / "zarr.json").write_text(json.dumps(meta))
    per_shard = tuple(s // c for s, c in zip(shard_shape, inner_shape))
    shard_grid = tuple(int(np.ceil(dim / s)) for dim, s in zip(data.shape, shard_shape))
    idx_bytes = int(np.prod(per_shard)) * 16 + 4
    for shard_idx in np.ndindex(*shard_grid):
        if skip_shards and shard_idx in skip_shards:
            continue
        entries = []
        payloads = []
        cursor = idx_bytes if index_location == "start" else 0
        for local_idx in np.ndindex(*per_shard):
            chunk_idx = tuple(s * p + loc for s, p, loc in zip(shard_idx, per_shard, local_idx))
            if bad_bounds_chunks and chunk_idx in bad_bounds_chunks:
                entries.append(bad_bounds_chunks[chunk_idx])
            elif skip_chunks and chunk_idx in skip_chunks:
                entries.append(((1 << 64) - 1, (1 << 64) - 1))
            else:
                slices = tuple(slice(ci * c, (ci + 1) * c) for ci, c in zip(chunk_idx, inner_shape))
                raw = data[slices].tobytes()
                entries.append((cursor, len(raw)))
                payloads.append(raw)
                cursor += len(raw)
        idx_raw = b"".join(off.to_bytes(8, "little") + n.to_bytes(8, "little") for off, n in entries)
        checksum = zarr2._crc32c(idx_raw)
        if corrupt_index_shards and shard_idx in corrupt_index_shards:
            checksum ^= 1
        idx_raw += checksum.to_bytes(4, "little")
        shard_bytes = (idx_raw + b"".join(payloads)) if index_location == "start" else (b"".join(payloads) + idx_raw)
        p = directory / "c" / Path(*(str(i) for i in shard_idx))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(shard_bytes)


def test_crc32c_vectors_and_table_fallback(monkeypatch):
    vectors = [
        (b"", 0x00000000),
        (b"123456789", 0xE3069283),
        (bytes(32), 0x8A9136AA),
        (bytes(i & 0xFF for i in range(65536)), 0xA224AF3D),
    ]
    for payload, expected in vectors:
        actual = zarr2._crc32c(payload)
        assert type(actual) is int
        assert actual == expected
        assert zarr2._crc32c_table(payload) == expected

    monkeypatch.setattr(zarr2, "_native_crc32c", None)
    for payload, expected in vectors:
        actual = zarr2._crc32c(payload)
        assert type(actual) is int
        assert actual == expected


def test_v3_crc32c_and_shard_error_paths(tmp_path):
    payload = b"hello zarr v3"
    valid = payload + zarr2._crc32c(payload).to_bytes(4, "little")
    codecs = ({"name": "bytes"}, {"name": "crc32c"})
    assert zarr2._decode_v3(codecs, valid, len(payload)) == payload

    with pytest.raises(zarr2.ZarrError, match="truncated Zarr v3 crc32c payload"):
        zarr2._decode_v3(codecs, b"123", len(payload))
    with pytest.raises(zarr2.ZarrError, match="Zarr v3 crc32c checksum mismatch"):
        zarr2._decode_v3(codecs, valid[:-1] + bytes([valid[-1] ^ 0xFF]), len(payload))

    # Corrupt shard index checksum
    data = np.arange(16, dtype="uint8").reshape(2, 2, 4)
    corrupt_root = tmp_path / "corrupt"
    _write_v3_sharded_array(corrupt_root, data, (2, 2, 4), (1, 2, 2), corrupt_index_shards={(0, 0, 0)})
    with pytest.raises(zarr2.ZarrError, match="Zarr shard index crc32c mismatch"):
        zarr2.read_region(corrupt_root, (0, 0, 0), (2, 2, 4))

    # Invalid shard entry bounds (past EOF and > 257 MiB)
    for name, bad_entry in (("past_eof", (10_000, 4)), ("too_large", (0, (257 << 20) + 1))):
        bounds_root = tmp_path / name
        _write_v3_sharded_array(bounds_root, data, (2, 2, 4), (1, 2, 2), bad_bounds_chunks={(0, 0, 0): bad_entry})
        with pytest.raises(zarr2.ZarrError, match="invalid Zarr shard entry bounds"):
            zarr2.read_region(bounds_root, (0, 0, 0), (2, 2, 4))


def test_sharded_read_region_verifies_index_once_per_shard(tmp_path, monkeypatch):
    data = np.arange(2 * 4 * 12, dtype="uint8").reshape(2, 4, 12)
    _write_v3_sharded_array(
        tmp_path,
        data,
        shard_shape=(2, 4, 4),
        inner_shape=(1, 2, 2),
        skip_shards={(0, 0, 2)},
        skip_chunks={(0, 1, 1)},
    )
    calls = 0
    real_crc32c = zarr2._crc32c

    def counting_crc32c(buf: bytes) -> int:
        nonlocal calls
        calls += 1
        return real_crc32c(buf)

    monkeypatch.setattr(zarr2, "_crc32c", counting_crc32c)
    values, present = zarr2.read_region(tmp_path, (0, 0, 0), (2, 4, 12), level="0")

    # 2 existing shards (8 inner chunks each) + 1 missing shard (8 inner chunks):
    # only the 2 existing shards should have their index verified once each.
    assert calls == 2
    assert not present[:, :, 8:12].any()
    assert not present[0, 2:4, 2:4].any()
    assert present[1, :, 0:8].all()
    assert np.array_equal(values[1, :, 0:8], data[1, :, 0:8])
    assert np.array_equal(values[0, 0:2, 0:8], data[0, 0:2, 0:8])


def test_sharded_read_region_closes_handles_on_error(tmp_path, monkeypatch):
    data = np.arange(2 * 2 * 8, dtype="uint8").reshape(2, 2, 8)
    _write_v3_sharded_array(
        tmp_path,
        data,
        shard_shape=(2, 2, 4),
        inner_shape=(1, 2, 2),
        corrupt_index_shards={(0, 0, 1)},
    )
    opened: list = []
    real_open = Path.open

    def tracking_open(self: Path, *args, **kwargs):
        fh = real_open(self, *args, **kwargs)
        if "/c/" in self.as_posix():
            opened.append(fh)
        return fh

    monkeypatch.setattr(Path, "open", tracking_open)
    with pytest.raises(zarr2.ZarrError, match="Zarr shard index crc32c mismatch"):
        zarr2.read_region(tmp_path, (0, 0, 0), (2, 2, 8), level="0")

    assert len(opened) == 2
    assert all(fh.closed for fh in opened)


def test_sharded_read_region_caps_open_handles_and_reopens_without_reverifying(tmp_path, monkeypatch):
    # 3 shards along X, each containing 2 inner chunks along Z.
    # Iteration visits (z=0, x=0..2) then (z=1, x=0..2), forcing eviction and re-open when max_open=2.
    data = np.arange(4 * 2 * 6, dtype="uint8").reshape(4, 2, 6)
    _write_v3_sharded_array(tmp_path, data, shard_shape=(4, 2, 2), inner_shape=(2, 2, 2))
    monkeypatch.setattr(zarr2, "_MAX_OPEN_SHARDS", 2)

    crc_calls = 0
    real_crc32c = zarr2._crc32c

    def counting_crc32c(buf: bytes) -> int:
        nonlocal crc_calls
        crc_calls += 1
        return real_crc32c(buf)

    opened: list = []
    max_open_seen = 0
    real_open = Path.open

    def tracking_open(self: Path, *args, **kwargs):
        nonlocal max_open_seen
        fh = real_open(self, *args, **kwargs)
        if "/c/" in self.as_posix():
            opened.append(fh)
            open_now = sum(1 for item in opened if not item.closed)
            max_open_seen = max(max_open_seen, open_now)
        return fh

    monkeypatch.setattr(zarr2, "_crc32c", counting_crc32c)
    monkeypatch.setattr(Path, "open", tracking_open)

    values, present = zarr2.read_region(tmp_path, (0, 0, 0), (4, 2, 6), level="0")
    assert present.all()
    assert np.array_equal(values, data)
    assert crc_calls == 3
    assert max_open_seen <= 2
    assert len(opened) > 3
    assert all(fh.closed for fh in opened)
