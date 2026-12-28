"""Stage native CT and field for the PHerc1447 lower fold. No resampling."""

import argparse
import asyncio
import hashlib
import itertools
import json
import time
from pathlib import Path

import aiohttp
import google_crc32c
import numpy as np
from numcodecs import blosc

CT = (
    "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1447/volumes/"
    "20250521151220-8.640um-1.2m-116keV-masked.zarr/0"
)
W = (
    "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/"
    "c58fda022e2522da49bc8affa3eebdbbef437ad5/wsm_fibres/field_wsm_fibres.zarr"
)
CT_META = "55afda2ebb68ddb376a33f87d8d624683162e9cef3bc7d36fc5fb92eb1b9fb60"
W_META = "8c1e4f658fda730ce9715c374d6d6bd3544ff2ea782d3a1afac62749895061eb"
CT_LO, CT_HI = np.array([20736, 4480, 2816]), np.array([21888, 5504, 3456])
SHIFT = np.array([0, 480, 0])  # W origin ZYX in CT units.
W_LO, W_HI = (CT_LO - SHIFT) // 2 - 1, (CT_HI - SHIFT) // 2 + 1
CT_D, W_D = np.array([128] * 3), np.array([64, 256, 256])
PER = np.array([2, 8, 8])
CAP = int(1.65 * (1 << 30))
# Raw, contiguous ZYX bytes are independent of the NumPy header version.
# CT checked against the 360 object ETags, field from the revision above.
PAYLOAD = {
    "ct": "6f8e915489a382dc97c6ea377d5611ec2ca1ee42f094dc11efb0050e64e53565",
    "field": "18e7a67b9e00650fa4a572a1ccb5e3dbae7fe927544fc3a7f89f47c120c72134",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_payload(name, array):
    if sha(array) != PAYLOAD[name]:
        raise ValueError(f"{name} payload differs from the verified source crop")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def keys(lo, hi, d):
    return list(
        itertools.product(*(range(a, b + 1) for a, b in zip(lo // d, (hi - 1) // d)))
    )


def spans(coord, lo, hi, d):
    base = np.asarray(coord) * d
    a, b = np.maximum(base, lo), np.minimum(base + d, hi)
    return tuple(map(slice, a - base, b - base)), tuple(map(slice, a - lo, b - lo))


def index(data):
    if len(data) != 2052 or google_crc32c.value(data[:-4]) != int.from_bytes(
        data[-4:], "little"
    ):
        raise ValueError("invalid shard index CRC32C or length")
    return np.frombuffer(data[:-4], "<u8").reshape(2, 8, 8, 2)


def create_output(path, lo, hi, dtype):
    # NPY headers require Python integer literals, not NumPy constructors.
    shape = tuple(map(int, hi - lo))
    return np.lib.format.open_memmap(path, mode="w+", shape=shape, dtype=dtype)


def key(k):
    return "/".join(map(str, k))


async def main(opts):
    root = opts.output
    root.mkdir(parents=True, exist_ok=True)
    blosc.set_nthreads(1)
    start = time.monotonic()
    total = 0
    report = {
        "schema": "pherc1447-lower-fold-v1",
        "axis_order": "zyx",
        "voxel_um": 8.64,
        "ct_origin_xyz": CT_LO[::-1].tolist(),
        "field_origin_xyz": (W_LO * 2 + SHIFT)[::-1].tolist(),
        "ct_spacing_xyz": [1, 1, 1],
        "field_spacing_xyz": [2, 2, 2],
        "ct_shape_zyx": (CT_HI - CT_LO).tolist(),
        "field_shape_zyx": (W_HI - W_LO).tolist(),
        "field_source_start_zyx": W_LO.tolist(),
        "ct_source": CT,
        "field_source": W,
        "ct_metadata_sha256": CT_META,
        "field_metadata_sha256": W_META,
    }
    complete = root / "frame.json"
    if complete.exists():
        old = json.loads(complete.read_text())
        if not all(old.get(k) == v for k, v in report.items()):
            raise ValueError("unexpected frame in output directory")
        for name in ("ct", "field"):
            if (
                digest(root / (name + ".npy")) != old[name + "_sha256"]
                or json.loads((root / (name + ".json")).read_text())["sha256"]
                != old[name + "_sha256"]
            ):
                raise ValueError("existing output digest mismatch")
            check_payload(name, np.load(root / (name + ".npy"), mmap_mode="r"))
        print("verified", root)
        return
    expected = int(np.prod(CT_HI - CT_LO) + np.prod(W_HI - W_LO) * 4) + 4096
    if expected > CAP:
        raise ValueError("output exceeds budget")
    if not 1 <= opts.jobs <= 24:
        raise ValueError("choose 1 to 24 workers")
    sem = asyncio.Semaphore(opts.jobs)
    async with aiohttp.ClientSession(
        trust_env=True,
        connector=aiohttp.TCPConnector(limit=opts.jobs, ttl_dns_cache=300),
    ) as client:

        async def fetch(url, span=None, n=None):
            nonlocal total
            for i in range(6):
                try:
                    async with (
                        sem,
                        client.get(
                            url,
                            headers={"Range": "bytes=" + span} if span else {},
                            timeout=aiohttp.ClientTimeout(total=90),
                        ) as r,
                    ):
                        if r.status != (206 if span else 200):
                            raise ValueError(f"HTTP {r.status}")
                        if (
                            span
                            and not span.startswith("-")
                            and not r.headers.get("Content-Range", "").startswith(
                                "bytes " + span + "/"
                            )
                        ):
                            raise ValueError("unexpected byte range")
                        if n and r.content_length is not None and r.content_length != n:
                            raise ValueError("invalid HTTP payload length")
                        data = bytearray()
                        async for buf in r.content.iter_chunked(1 << 18):
                            total += len(buf)
                            if total > CAP:
                                raise RuntimeError("download exceeds budget")
                            data.extend(buf)
                            if len(data) > (n or 16384):
                                raise ValueError("unexpected size")
                        if n and len(data) != n:
                            raise ValueError("truncated payload")
                        return bytes(data)
                except (TimeoutError, aiohttp.ClientError, ValueError) as exc:
                    if i == 5:
                        raise
                    print("retry", url[-18:], str(exc)[:80], flush=True)
                    await asyncio.sleep(0.6 * (i + 1))

        async def stage(name, lo, hi, d, dtype):
            field = name == "field"
            meta = await fetch(W + "/zarr.json" if field else CT + "/.zarray")
            if sha(meta) != (W_META if field else CT_META):
                raise ValueError("source metadata changed")
            if field:
                a = json.loads(meta)["attributes"]
                if not (
                    np.array_equal(a["spacing_xyz_um"], [17.28] * 3)
                    and np.allclose(np.array(a["origin_xyz_um"]) / 8.64, SHIFT[::-1])
                ):
                    raise ValueError("frame mismatch")
            target = root / (name + ".npy")
            tmp = root / (name + ".part.npy")
            if target.exists():
                checks = root / (name + ".json")
                if not checks.exists() or json.loads(checks.read_text())[
                    "sha256"
                ] != digest(target):
                    raise ValueError("incomplete or altered output")
                check_payload(name, np.load(target, mmap_mode="r"))
                report[name + "_sha256"] = digest(target)
                return
            out = create_output(tmp, lo, hi, dtype)
            tasks = keys(lo, hi, d)
            lookup = {}
            if field:

                async def header(s):
                    lookup[s] = index(await fetch(W + "/c/" + key(s), "-2052", 2052))

                await asyncio.gather(
                    *(header(s) for s in {tuple(k // PER) for k in tasks})
                )

            def insert(k, raw):
                data = blosc.decompress(raw) if field else raw
                arr = np.frombuffer(data, dtype=dtype).reshape(tuple(d))
                src, dst = spans(k, lo, hi, d)
                view = arr[src]
                if field and not np.all(np.isfinite(view)):
                    raise ValueError("nonfinite field")
                out[dst] = view
                return {"sha256": sha(raw), "crop": sha(view.tobytes()), "n": len(raw)}

            queue = iter(tasks)
            completed = {}

            async def worker():
                for k in queue:
                    reuse = False
                    if field:
                        s = tuple(k // PER)
                        off, size = map(int, lookup[s][tuple(k % PER)])
                        if not 0 < size <= 17 * (1 << 20):
                            raise ValueError("invalid field chunk bytes")
                        raw = await fetch(
                            W + "/c/" + key(s), f"{off}-{off + size - 1}", size
                        )
                    else:
                        cache = (
                            opts.ct_cache / "_".join(map(str, k))
                            if opts.ct_cache
                            else None
                        )
                        if cache and cache.is_file():
                            raw = cache.read_bytes()
                            reuse = True
                        else:
                            raw = await fetch(CT + "/" + key(k), n=128**3)
                    item = await asyncio.to_thread(insert, k, raw)
                    item["reuse"] = reuse
                    completed[key(k)] = item
                    if len(completed) % 15 == 0 or len(completed) == len(tasks):
                        print(
                            name,
                            len(completed),
                            "/",
                            len(tasks),
                            total,
                            round(time.monotonic() - start, 1),
                            flush=True,
                        )

            await asyncio.gather(
                *(
                    worker()
                    for _ in range(opts.jobs if not field else min(opts.jobs, 5))
                )
            )
            out.flush()
            out = None
            check = np.load(tmp, mmap_mode="r")
            for k in tasks:
                _, dst = spans(k, lo, hi, d)
                if sha(check[dst].tobytes()) != completed[key(k)]["crop"]:
                    raise ValueError("inconsistent staged crop")
            check_payload(name, check)
            del check
            checksum = await asyncio.to_thread(digest, tmp)
            (root / (name + ".json")).write_text(
                json.dumps({"sha256": checksum, "chunks": completed}, sort_keys=True)
            )
            report[name + "_sha256"] = checksum
            tmp.replace(target)
            print("complete", name, checksum, flush=True)

        await asyncio.gather(
            stage("ct", CT_LO, CT_HI, CT_D, "u1"),
            stage("field", W_LO, W_HI, W_D, "<f4"),
        )
    report["network_bytes"] = total
    report["elapsed_s"] = time.monotonic() - start
    path = root / "frame.part"
    path.write_text(json.dumps(report, indent=2))
    path.replace(complete)
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--ct-cache", type=Path)
    p.add_argument("--jobs", type=int, default=10)
    asyncio.run(main(p.parse_args()))
