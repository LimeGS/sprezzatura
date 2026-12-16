"""Fail before training when sample identities, inputs or splits disagree."""

import hashlib
import json
from collections import Counter
from pathlib import Path


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signature():
    root = Path(__file__).parent
    return {
        p.name: digest(p)
        for p in sorted(root.iterdir())
        if p.suffix in {".py", ".json"}
    }


def verify(path, required=("train", "validation")):
    path = Path(path).resolve()
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError("Manifest must be a list of cubes")
    ids = set()
    hashes = {}
    scrolls = {}
    counts = Counter()
    from .prepare import SOURCES, Cube

    pinned = {d.id: d for d in (Cube(*line.split()) for line in SOURCES)}
    for r in rows:
        s = r["split"]
        if s not in ("train", "validation", "test") or r["voxel_size_um"] != 9.0:
            raise ValueError("Need train/validation/test and 9 µm spacing")
        if r["id"] in ids or not r["id"]:
            raise ValueError("Missing or repeated cube ID")
        ids.add(r["id"])
        if scrolls.setdefault(r["scroll"], s) != s:
            raise ValueError("Physical scroll leaks across splits")
        if "source" in r:
            physical = pinned.get(r["id"])
            source = r["source"]
            if (
                physical is None
                or physical.scroll != r["scroll"]
                or source["nml_sha256"] != physical.nml_sha256
                or source["ct_sha256"] != physical.tiff_sha256
                or source["origin_zyx"] != physical.origin.tolist()
                or r["shape"] != [physical.side] * 3
            ):
                raise ValueError("Dataset004 source identity or dimensions changed")
        for key in ("ct", "annotations", "background"):
            if key == "background" and key not in r:
                continue
            file = (path.parent / r[key]).resolve()
            if not file.is_relative_to(path.parent):
                raise ValueError("Input lies outside the dataset root")
            d = digest(file)
            if d != r[key + "_sha256"]:
                raise ValueError("Data checksum mismatch: " + str(file))
            if key != "background" and hashes.setdefault(d, s) != s:
                raise ValueError("Duplicate input across splits")
        counts[s] += 1
    for s in required:
        if not counts[s]:
            raise ValueError(f"Missing split {s}")
    return digest(path), rows


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("manifest")
    fingerprint, rows = verify(p.parse_args().manifest)
    print(fingerprint, Counter(r["split"] for r in rows))
