"""Build or verify spatially disjoint raw uint8 CT cohorts for quantization."""

import argparse
import hashlib
import itertools
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

SOURCE = (
    "https://dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/"
    "volumes_zarr_standardized/54keV_7.91um_Scroll1A.zarr/0/"
)
VOLUME = "PHercParis4-Scroll1A-7.91um"
SPLITS = ("calibration", "search", "validation")
SCHEMA = "sprezzatura-ct-v1"
PILOT = [(58, 30, 40), (44, 25, 26), (72, 35, 35)]


def check_geometry(side, windows):
    if type(side) is not int or not 32 <= side <= 512 or side % 16:
        raise ValueError("expected a multiple of 16 from 32 to 512")
    if not isinstance(windows, list) or not windows:
        raise ValueError("empty or invalid dataset")
    splits = set()
    seen = {}
    for row in windows:
        if not isinstance(row, dict) or row.get("split") not in SPLITS:
            raise ValueError("invalid split")
        splits.add(row["split"])
        for field in ("volume", "source"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"missing {field}")
        if "label" in row and (
            not isinstance(row["label"], str) or not row["label"].strip()
        ):
            raise ValueError("invalid label")
        origin = row.get("origin_zyx")
        if (
            not isinstance(origin, list)
            or len(origin) != 3
            or not all(type(x) is int and x >= 0 for x in origin)
        ):
            raise ValueError("invalid ZYX origin")
        previous = seen.setdefault(row["volume"], [])
        for point in previous:
            if all(abs(x - y) < side for x, y in zip(point, origin, strict=True)):
                raise ValueError(f"overlap between {origin} and {point}")
        previous.append(origin)
    if splits != set(SPLITS):
        raise ValueError("all three splits must be represented")


def load_manifest(path):
    """Read a trusted local manifest, verify all payloads, resolve their paths."""
    path = Path(path).resolve()
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ValueError("unexpected CT manifest schema")
    check_geometry(doc.get("side"), doc.get("windows"))
    hashes = set()
    for row in doc["windows"]:
        raw = (path.parent / row["path"]).resolve(strict=True)
        if not raw.is_file() or raw.stat().st_size != doc["side"] ** 3:
            raise ValueError(f"unexpected CT size at {raw}")
        with raw.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != row.get("sha256") or digest in hashes:
            raise ValueError(f"bad or duplicate digest at {raw}")
        hashes.add(digest)
        row["path"] = str(raw)
    return doc


def plan(side, pilot=False):
    """Use fixed physically separated Z bands. Retain the split across resolutions."""
    if pilot:
        entries = zip(PILOT, SPLITS, strict=True)
    else:
        entries = (
            ((z, y, x), split)
            for z, split in zip((34, 48, 62, 76), (SPLITS[0], *SPLITS), strict=True)
            for y, x in itertools.product(range(23, 39, 2), range(23, 39, 2))
        )
    offset = (128 if side <= 128 else 256) // 2 - side // 2
    return [
        {
            "source": SOURCE,
            "volume": VOLUME,
            "split": split,
            "origin_zyx": [128 * k + offset for k in key],
        }
        for key, split in entries
    ]


def fetch(key):
    for attempt in range(4):
        try:
            with urlopen(SOURCE + key, timeout=40) as response:
                return response.read(3 << 20)
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def get_cube(origin, side):
    import numpy as np
    from numcodecs import Blosc

    codec = Blosc()
    out = np.empty((side,) * 3, dtype="u1")
    axes = [range(x // 128, (x + side - 1) // 128 + 1) for x in origin]
    for chunk in itertools.product(*axes):
        payload = fetch("/".join(map(str, chunk)))
        if len(payload) < 16 or int.from_bytes(payload[4:8], "little") != 128**3:
            raise ValueError(f"unexpected Blosc chunk {chunk}")
        data = np.frombuffer(codec.decode(payload), dtype="u1").reshape((128,) * 3)
        delta = [128 * k - x for k, x in zip(chunk, origin, strict=True)]
        src = tuple(slice(max(-d, 0), min(128, side - d)) for d in delta)
        dst = tuple(slice(max(d, 0), min(side, d + 128)) for d in delta)
        out[dst] = data[src]
    return out.tobytes()


def build(directory, side, windows, jobs):
    check_geometry(side, windows)
    metadata = json.loads(fetch(".zarray"))
    if (
        metadata["chunks"] != [128] * 3
        or metadata["dtype"] != "|u1"
        or metadata["compressor"]["id"] != "blosc"
        or metadata["filters"]
        or metadata["order"] != "C"
        or metadata["dimension_separator"] != "/"
    ):
        raise ValueError("unsupported upstream array")
    directory.mkdir(parents=True, exist_ok=False)

    def write(item):
        i, row = item
        if row["source"] != SOURCE or row["volume"] != VOLUME:
            raise ValueError("this builder only downloads Scroll1A")
        if any(
            x + side > n
            for x, n in zip(row["origin_zyx"], metadata["shape"], strict=True)
        ):
            raise ValueError("outside scan")
        data = get_cube(row["origin_zyx"], side)
        name = f"{i:04d}.raw"
        (directory / name).write_bytes(data)
        return dict(row, path=name, sha256=hashlib.sha256(data).hexdigest())

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        records = list(pool.map(write, enumerate(windows)))
    result = directory / "manifest.json"
    tmp = directory / ".pending.json"
    tmp.write_text(
        json.dumps({"schema": SCHEMA, "side": side, "windows": records}, indent=2)
        + "\n"
    )
    load_manifest(tmp)
    tmp.rename(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", type=Path, help="new output directory or manifest for --verify"
    )
    parser.add_argument("--side", type=int, choices=(32, 64, 96, 128, 192), default=128)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=4)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--verify", action="store_true")
    options.add_argument("--pilot", action="store_true")
    options.add_argument(
        "--regions", type=Path, help="JSON list of labelled Scroll1A regions"
    )
    args = parser.parse_args()
    if args.verify:
        doc = load_manifest(args.path)
        print(f"Verified {len(doc['windows'])} cubes of side {doc['side']}")
        return
    rows = (
        json.loads(args.regions.read_text())
        if args.regions
        else plan(args.side, args.pilot)
    )
    print(build(args.path, args.side, rows, args.jobs))


if __name__ == "__main__":
    main()
