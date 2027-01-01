"""Cross-check C++ and installed SDK reads against vc_reader, Zarr and NumPy."""

import hashlib
import json
import os
import runpy
import subprocess
import sys
from collections.abc import Callable
from itertools import permutations, product
from pathlib import Path
from tempfile import TemporaryDirectory

import numcodecs as nc
import numpy as np
import zarr
from zarr import codecs as zc

fixture = runpy.run_path(str(Path(__file__).with_name("ct_fixture.py")))
Volume = fixture["installed_module"]("_volume").Volume


def samples(dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    info = np.iinfo(dtype)
    if info.bits == 64:
        # Exercise signed and unsigned wrap without silently rounding to
        # binary64. The largest representable integers are one ULP below
        # 2**63 and 2**64 respectively. Check the true maxima separately.
        signed = info.min < 0
        upper = info.max + 1 - (1024 if signed else 2048)
        values = [upper, info.min, 1, -1 if signed else 0, 2**53 + 2, 2**53 - 1]
        return np.resize(np.array(values, dtype=dtype), shape).astype(dtype)
    data = (
        np.random.default_rng(42)
        .integers(info.min, info.max, size=shape, endpoint=True)
        .astype(dtype)
    )
    data[0, 0, :2] = [info.max, info.min]
    return data


def reject_crop(group: Path) -> None:
    # A fresh session must fail in the decoder, independently of stale pins.
    volume = Volume(str(group), level=0, cache=None, offline=True)
    with np.testing.assert_raises_regex(ValueError, "^Cannot decode native CT crop$"):
        volume.read((0, 0, 0), volume.shape)


def compare(
    executable: Path, root: Path, decode_chunk: Callable[[bytes, dict], bytes]
) -> tuple[int, int]:
    group = root / "source.zarr"
    source = fixture["ome_level"](group)
    library = Path(os.environ["SPREZZATURA_LIBRARY"])
    decoder = hashlib.sha256(library.read_bytes()).hexdigest()
    expected = root / "reference.npy"
    command = [executable, "--compare", source, expected]
    shape, chunks = (3, 5, 7), (2, 3, 4)
    cases = rejected = 0
    codecs = (None, nc.Zlib(), nc.GZip(), nc.Zstd(), nc.Blosc(), nc.LZ4())
    dtypes = ("|u1", "<u2", ">i2", "<i4", "<i8", ">i8", "<u8", ">u8")
    for dtype, order, mode, codec in product(
        dtypes, "CF", ("delta", "shuffle", "both"), codecs
    ):
        data = samples(dtype, shape)
        # A three-byte shuffle crosses element boundaries for every dtype.
        filters = {
            "delta": (nc.Delta(dtype),),
            "shuffle": (nc.Shuffle(3),),
            "both": (nc.Delta(dtype), nc.Shuffle(data.itemsize)),
        }[mode]
        metadata = {
            "zarr_format": 2,
            "dtype": dtype,
            "shape": shape,
            "chunks": chunks,
            "order": order,
            "filters": [f.get_config() for f in filters],
            "compressor": codec.get_config() if codec else None,
            "fill_value": 0,
            "dimension_separator": "/",
        }
        (source / ".zarray").write_text(json.dumps(metadata))
        pins = {}
        for index in np.ndindex(2, 2, 2):
            tile = np.zeros(chunks, dtype=dtype)
            span = tuple(slice(i * n, (i + 1) * n) for i, n in zip(index, chunks))
            crop = data[span]
            tile[tuple(slice(n) for n in crop.shape)] = crop
            raw = tile.tobytes(order=order)
            for transform in filters:
                raw = transform.encode(raw)
            encoded = bytes(codec.encode(raw) if codec else raw)
            if decode_chunk(encoded, metadata) != tile.tobytes():
                raise ValueError("vc_reader disagrees with the source")
            chunk = source.joinpath(*map(str, index))
            chunk.parent.mkdir(parents=True, exist_ok=True)
            chunk.write_bytes(encoded)
            key = chunk.relative_to(group).as_posix()
            pins[key] = hashlib.sha256(encoded).hexdigest()
        np.save(expected, data)
        subprocess.run(command, check=True)

        volume = Volume(str(group), level=0, cache=None, offline=True)
        identity = {
            "source": str(group.resolve()),
            "level": 0,
            "metadata_sha256": {
                key: hashlib.sha256((group / key).read_bytes()).hexdigest()
                for key in (".zattrs", "0/.zarray")
            },
            "decoder_sha256": decoder,
        }
        if (
            volume.identity != identity
            or volume.shape != shape
            or volume.chunks != chunks
            or volume.dtype != data.dtype
            or volume.spacing_xyz != [4, 4, 4]
            or volume.origin_xyz != [20, 40, 80]
        ):
            raise ValueError("SDK OME geometry or source identity mismatch")
        native = data.astype(data.dtype.newbyteorder("="), copy=False)
        np.testing.assert_array_equal(
            volume.read(chunks, shape), native[2:, 3:, 4:], strict=True
        )
        if volume.pins != {"0/1/1/1": pins["0/1/1/1"]}:
            raise ValueError("SDK edge crop pinned the wrong chunks")
        np.testing.assert_array_equal(
            volume.read((0, 0, 0), shape), native, strict=True
        )
        if volume.pins != pins:
            raise ValueError("SDK chunk digests differ from the encoded tiles")
        volume.confirm()
        cases += 1
        if mode == "delta" and codec is None and data.itemsize == 8:
            # Only the Zarr data contains the inexact integer. The NPY
            # reference stays valid, so its decoder cannot cause this error.
            extreme = data[:2, :3, :4].copy()
            extreme[1, 1, 1] = np.iinfo(dtype).max
            encoded = bytes(filters[0].encode(extreme.tobytes(order=order)))
            if decode_chunk(encoded, metadata) != extreme.tobytes():
                raise ValueError("vc_reader changed the integer maximum")
            (source / "0/0/0").write_bytes(encoded)
            result = subprocess.run(
                command, check=False, capture_output=True, text=True
            )
            if (
                result.returncode != 1
                or result.stderr.strip() != "array integer loses precision in binary64"
            ):
                raise ValueError(f"64-bit precision rejection failed: {result}")
            reject_crop(group)
            rejected += 1

    # The last case uses an LZ4 block. Prove that size and payload errors
    # fail in the decoder, before the reference comparison.
    chunk = source / "0/0/0"
    valid = chunk.read_bytes()
    for corrupt, message in (
        (valid[:3], "missing LZ4 block"),
        (bytes(4) + valid[4:], "bad LZ4 chunk size"),
        (valid[:-1], "invalid LZ4 block"),
        (valid + b"!", "invalid LZ4 block"),
    ):
        chunk.write_bytes(corrupt)
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        if result.returncode != 1 or result.stderr.strip() != message:
            raise ValueError(f"LZ4 rejection failed: {result}")
        reject_crop(group)
    with np.testing.assert_raises_regex(ValueError, "^source chunk changed$"):
        volume.confirm()
    chunk.write_bytes(valid)
    with (group / ".zattrs").open("a") as attrs:
        attrs.write("\n")
    with np.testing.assert_raises_regex(ValueError, "^source metadata changed$"):
        volume.confirm()
    return cases, rejected


def compare_v3(executable: Path, root: Path) -> int:
    source = root / "regular.zarr"
    expected = root / "regular.npy"
    command = [executable, "--compare", source, expected]
    shape = (3, 5, 7)
    grid = np.arange(np.prod(shape)).reshape(shape)
    codecs = (None, zc.GzipCodec(), zc.BloscCodec(), zc.ZstdCodec(checksum=True))
    dtypes = ("bool", "u1", "i1", "u2", "i2", "u4", "i4", "u8", "i8", "f2", "f4", "f8")
    count = 0
    for dtype, key, separator, endian, codec in product(
        dtypes, ("v2", "default"), (".", "/"), ("little", "big"), codecs
    ):
        dt = np.dtype(dtype)
        if dt.kind == "b":
            data = grid % 3 != 0
        elif dt.kind == "f":
            data = ((grid - 48) / 16).astype(dt)
        else:
            data = samples(dtype, shape)
        compressors = [codec] if codec else []
        if separator == "/":
            compressors.append(zc.Crc32cCodec())
        zarr.create_array(
            store=source,
            zarr_format=3,
            data=data,
            chunks=(2, 3, 4),
            serializer=zc.BytesCodec(endian=endian),
            compressors=compressors,
            chunk_key_encoding={"name": key, "configuration": {"separator": separator}},
            config={"write_empty_chunks": True},
            overwrite=True,
        )
        reference = zarr.open_array(source, mode="r")[:]
        np.testing.assert_array_equal(reference, data, strict=True)
        # The C++ reader reports the byte order of the physical serializer.
        stored = dt.newbyteorder("<" if endian == "little" else ">")
        np.save(expected, reference.astype(stored, copy=False))
        subprocess.run(command, check=True)
        count += 1

    # The last array is zstd + CRC32C. Corruption must fail the outer
    # checksum before any compressed bytes reach the decompressor.
    chunk = source / "c/0/0/0"
    corrupt = bytearray(chunk.read_bytes())
    corrupt[0] ^= 1
    chunk.write_bytes(corrupt)
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode != 1 or result.stderr.strip() != "Zarr CRC32C mismatch":
        raise ValueError(f"CRC32C rejection failed: {result}")
    return count


def compare_transpose(executable: Path, root: Path) -> int:
    source = root / "transpose.zarr"
    expected = root / "transpose.npy"
    count = 0
    for dtype, order in product(("u1", "i2", "u4", "f8"), permutations(range(3))):
        data = (np.arange(3 * 5 * 7).reshape(3, 5, 7) - 52).astype(dtype)
        zarr.create_array(
            store=source,
            zarr_format=3,
            data=data,
            chunks=(2, 3, 4),
            filters=[zc.TransposeCodec(order=order)],
            overwrite=True,
        )
        reference = zarr.open_array(source, mode="r")[:]
        np.testing.assert_array_equal(reference, data, strict=True)
        np.save(expected, reference)
        subprocess.run([executable, "--compare", source, expected], check=True)
        count += 1
    return count


def check_remote_zarr_session(root: Path) -> None:
    """Verify remote Volume reads use native ZarrCache (not sz_read_crop_f64_v1)."""
    import os
    import shutil
    import threading
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    from unittest.mock import patch

    workflow_mod = fixture["installed_module"]("workflow")
    group = root / "remote_session.zarr"
    source = fixture["ome_level"](group)
    shape, chunks = (4, 4, 8), (2, 2, 2)
    data = np.arange(int(np.prod(shape)), dtype=np.uint16).reshape(shape)
    metadata = {
        "zarr_format": 2,
        "dtype": "<u2",
        "shape": list(shape),
        "chunks": list(chunks),
        "order": "C",
        "filters": None,
        "compressor": None,
        "fill_value": 0,
        "dimension_separator": ".",
    }
    (source / ".zarray").write_text(json.dumps(metadata))
    expected_pins = {}
    for cz, cy, cx in np.ndindex(2, 2, 4):
        tile = data[cz * 2 : (cz + 1) * 2, cy * 2 : (cy + 1) * 2, cx * 2 : (cx + 1) * 2]
        raw = tile.tobytes(order="C")
        (source / f"{cz}.{cy}.{cx}").write_bytes(raw)
        expected_pins[f"0/{cz}.{cy}.{cx}"] = hashlib.sha256(raw).hexdigest()

    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

    class FastHTTPServer(ThreadingHTTPServer):
        request_queue_size = 128

    cache = root / "remote_cache"
    lib = workflow_mod._library()

    # Regression 1: SSRF / plaintext HTTP / arbitrary host rejected by default.
    with patch.dict(os.environ, {"WF_TEST_ALLOW_LOOPBACK_HTTP": ""}):
        for bad_url in (
            "http://127.0.0.1:8080",
            "http://169.254.169.254/latest/meta-data",
            "http://vesuvius-challenge-open-data.s3.amazonaws.com/scroll",
            "https://example.com/scroll.zarr",
            "s3://other-bucket/scroll.zarr",
        ):
            with np.testing.assert_raises_regex(ValueError, "Vesuvius S3|HuggingFace"):
                Volume(bad_url, level=0, cache=cache, offline=True)

    # Even with WF_TEST_ALLOW_LOOPBACK_HTTP=1, non-loopback hosts remain rejected.
    with patch.dict(os.environ, {"WF_TEST_ALLOW_LOOPBACK_HTTP": "1"}):
        for bad_url in (
            "http://169.254.169.254/latest/meta-data",
            "http://localhost:8080/scroll",
            "https://example.com/scroll.zarr",
        ):
            with np.testing.assert_raises_regex(ValueError, "Vesuvius S3|HuggingFace"):
                Volume(bad_url, level=0, cache=cache, offline=True)

    def forbid_stateless(*_args, **_kwargs):
        raise AssertionError("Volume.read fell back to stateless sz_read_crop_f64_v1")

    with (
        patch.dict(os.environ, {"WF_TEST_ALLOW_LOOPBACK_HTTP": "1"}),
        patch.object(lib, "sz_read_crop_f64_v1", side_effect=forbid_stateless),
    ):
        with FastHTTPServer(
            ("127.0.0.1", 0), partial(QuietHandler, directory=str(group))
        ) as server:
            url = f"http://127.0.0.1:{server.server_port}"
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with Volume(url, level=0, cache=cache, offline=False) as vol:
                    np.testing.assert_array_equal(
                        vol.read((0, 0, 0), (2, 2, 2)), data[:2, :2, :2], strict=True
                    )
                    if vol.pins != {"0/0.0.0": expected_pins["0/0.0.0"]}:
                        raise ValueError("remote partial crop pinned unexpected chunks")
                    np.testing.assert_array_equal(
                        vol.read((0, 0, 0), shape), data, strict=True
                    )
                    if vol.pins != expected_pins:
                        raise ValueError("remote full crop pins mismatch")
                    if vol.stats["chunks_downloaded"] != 16:
                        raise ValueError(f"unexpected download count: {vol.stats}")
                    vol.confirm()
                if vol._session is not None:
                    raise ValueError(
                        "Volume context manager did not close native handle"
                    )
                with np.testing.assert_raises_regex(ValueError, "closed"):
                    vol.read((0, 0, 0), (2, 2, 2))
            finally:
                server.shutdown()
                thread.join()

        # Offline cache-only read after server shutdown.
        with Volume(url, level=0, cache=cache, offline=True) as off:
            np.testing.assert_array_equal(off.read((0, 0, 0), shape), data, strict=True)
            if off.stats["chunks_downloaded"] != 0:
                raise ValueError("offline cache read reported downloads")
            off.confirm()

            # Tamper with cached chunk -> confirm fails closed.
            cached_chunk = Path(off.stats["local_root"]) / "0.0.0"
            original_chunk = cached_chunk.read_bytes()
            cached_chunk.write_bytes(bytes(len(original_chunk)))
            with np.testing.assert_raises_regex(ValueError, "^source chunk changed$"):
                off.confirm()
            with (
                Volume(url, level=0, cache=cache, offline=True) as fresh,
                np.testing.assert_raises_regex(
                    ValueError, "^cached CT object changed$"
                ),
            ):
                fresh.read((0, 0, 0), (2, 2, 2))
            cached_chunk.write_bytes(original_chunk)

            # Tamper with cached .zarray -> confirm and fresh offline open fail closed.
            cached_meta = Path(off.stats["local_root"]) / ".zarray"
            original_meta = cached_meta.read_bytes()
            cached_meta.write_bytes(original_meta + b"\n")
            with np.testing.assert_raises_regex(
                ValueError, "^source metadata changed$"
            ):
                off.confirm()
            with np.testing.assert_raises_regex(
                ValueError, "^cached CT object changed$"
            ):
                Volume(url, level=0, cache=cache, offline=True)
            cached_meta.write_bytes(original_meta)

            # Regression 2: Existing offline cache without .pins/ or .pin-* opens and reads cleanly.
            shutil.rmtree(Path(off.stats["local_root"]) / ".pins")
            for pin_file in off.root.glob(".pin-*"):
                pin_file.unlink()
        with Volume(url, level=0, cache=cache, offline=True) as legacy_off:
            np.testing.assert_array_equal(
                legacy_off.read((0, 0, 0), shape), data, strict=True
            )
            legacy_off.confirm()

        # Regression 3: Sparse 404 chunks + Zarr v3 (OME zarr.json group + zarr.json array).
        v3_group = root / "remote_v3.zarr"
        v3_layer = v3_group / "0"
        (v3_layer / "c/0/0").mkdir(parents=True)
        (v3_group / "zarr.json").write_text(
            json.dumps(
                {
                    "zarr_format": 3,
                    "node_type": "group",
                    "attributes": {
                        "ome": {
                            "version": "0.5",
                            "multiscales": [
                                {
                                    "axes": [
                                        {
                                            "name": axis,
                                            "unit": "micrometer",
                                            "type": "space",
                                        }
                                        for axis in "zyx"
                                    ],
                                    "datasets": [
                                        {
                                            "path": "0",
                                            "coordinateTransformations": [
                                                {
                                                    "type": "scale",
                                                    "scale": [4.0, 4.0, 4.0],
                                                }
                                            ],
                                        }
                                    ],
                                }
                            ],
                        }
                    },
                }
            )
        )
        v3_shape, v3_chunks = (2, 2, 4), (2, 2, 2)
        v3_data = np.full(v3_shape, 9, dtype=np.uint8)
        v3_data[:, :, :2] = np.arange(8, dtype=np.uint8).reshape(2, 2, 2)
        (v3_layer / "zarr.json").write_text(
            json.dumps(
                {
                    "zarr_format": 3,
                    "node_type": "array",
                    "shape": list(v3_shape),
                    "data_type": "uint8",
                    "chunk_grid": {
                        "name": "regular",
                        "configuration": {"chunk_shape": list(v3_chunks)},
                    },
                    "chunk_key_encoding": {
                        "name": "default",
                        "configuration": {"separator": "/"},
                    },
                    "fill_value": 9,
                    "codecs": [
                        {"name": "bytes", "configuration": {"endian": "little"}}
                    ],
                }
            )
        )
        # Only write chunk c/0/0/0; c/0/0/1 returns HTTP 404 (sparse fill_value=9).
        (v3_layer / "c/0/0/0").write_bytes(v3_data[:, :, :2].tobytes(order="C"))

        v3_cache = root / "remote_v3_cache"
        with FastHTTPServer(
            ("127.0.0.1", 0), partial(QuietHandler, directory=str(v3_group))
        ) as v3_server:
            v3_url = f"http://127.0.0.1:{v3_server.server_port}"
            v3_thread = threading.Thread(target=v3_server.serve_forever, daemon=True)
            v3_thread.start()
            try:
                with Volume(v3_url, level=0, cache=v3_cache, offline=False) as v3_vol:
                    if v3_vol.format != "v3":
                        raise ValueError(
                            f"expected Zarr v3 format, got {v3_vol.format}"
                        )
                    np.testing.assert_array_equal(
                        v3_vol.read((0, 0, 0), v3_shape), v3_data, strict=True
                    )
                    if v3_vol.stats["chunks_absent"] != 1:
                        raise ValueError(
                            f"expected 1 sparse absent chunk: {v3_vol.stats}"
                        )
                    v3_vol.confirm()
            finally:
                v3_server.shutdown()
                v3_thread.join()

        # Offline read of the cached sparse Zarr v3 volume.
        with Volume(v3_url, level=0, cache=v3_cache, offline=True) as v3_off:
            np.testing.assert_array_equal(
                v3_off.read((0, 0, 0), v3_shape), v3_data, strict=True
            )
            v3_off.confirm()


if __name__ == "__main__":
    from vc_reader.reader import decode_chunk

    with TemporaryDirectory() as directory:
        executable = Path(sys.argv[1]).resolve(strict=True)
        checked, rejected = compare(executable, Path(directory), decode_chunk)
        if (checked, rejected) != (288, 8):
            raise ValueError("incomplete Zarr v2 matrix")
        print(
            f"PASS: C++ and SDK Volume: {checked} filtered Zarr v2 arrays, "
            f"{rejected} inexact integer rejections, 4 malformed LZ4 blocks, "
            "changed chunk and metadata pins"
        )
        check_remote_zarr_session(Path(directory))
        print(
            "PASS: Remote ZarrCache session parity, offline cache-only reads, "
            "tamper detection, handle cleanup, and no stateless fallback"
        )
        regular = compare_v3(executable, Path(directory))
        print(f"PASS: {regular} regular Zarr v3 arrays, 1 corrupted CRC32C payload")
        transposed = compare_transpose(executable, Path(directory))
        print(f"PASS: {transposed} Zarr v3 arrays across all rank-three permutations")
