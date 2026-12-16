"""Cross-check native reads against vc_reader, Zarr and the source array."""

import json
import subprocess
import sys
from itertools import permutations, product
from pathlib import Path
from tempfile import TemporaryDirectory

import numcodecs as nc
import numpy as np
import zarr
from vc_reader.reader import decode_chunk
from zarr import codecs as zc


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


def compare(executable: Path, root: Path) -> tuple[int, int]:
    source = root / "source.zarr"
    source.mkdir()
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
        np.save(expected, data)
        subprocess.run(command, check=True)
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


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        executable = Path(sys.argv[1]).resolve(strict=True)
        checked, rejected = compare(executable, Path(directory))
        print(
            f"PASS: {checked} filtered Zarr arrays, {rejected} inexact integer rejections, 4 malformed LZ4 blocks"
        )
        regular = compare_v3(executable, Path(directory))
        print(f"PASS: {regular} regular Zarr v3 arrays, 1 corrupted CRC32C payload")
        transposed = compare_transpose(executable, Path(directory))
        print(f"PASS: {transposed} Zarr v3 arrays across all rank-three permutations")
