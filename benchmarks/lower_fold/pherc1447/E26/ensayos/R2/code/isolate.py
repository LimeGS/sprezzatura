"""Run single-variable ablations and two-core reconstructions in isolated outputs."""

import hashlib
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from campaign import block, digest, read, require

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "run/retry-kit/tools"))
import fullrun as f
from native_sources import CT, FIELD, CTStore, Field


def run(mode, coord):
    cache = root / "run/cache"
    field = Field(FIELD, cache)
    ct = CTStore(CT, cache, sparse=True)
    name = block(coord)
    settings = read(root / "run/pilot/b_0169_0009_0005" / "AB/settings.json")
    require(
        field.metadata_sha == settings["field_meta"]
        and ct.metadata_sha == settings["ct_meta"],
        "metadata",
    )
    cli = os.environ["SPZ_CLI"]
    require(digest(Path(cli)) == settings["cli"], "binary")
    dest = root / mode / name
    dest.mkdir(exist_ok=False, parents=True)
    opts = SimpleNamespace(
        halo=12,
        work=dest,
        cli=cli,
        control=mode in ("jointAB","h14AB"),
        smooth_only=mode == "smooth",
        sheet_step=1.016,
        pack=False,
        max_sites=3000000,
        sigma=1,
        min_faces=24,
        retain_cli=True,
    )
    if mode.startswith("joint"):
        bounds = f.bounds

        def union(field, key, halo):
            a, _, lo, _ = bounds(field, key, halo)
            _, b, _, hi = bounds(field, (*key[:2], key[2] + 1), halo)
            return a, b, lo, hi

        f.bounds = union
    tag = hashlib.sha256(
        (
            mode + digest(Path(__file__)) + digest(Path(f.__file__)) + digest(Path(cli))
        ).encode()
    ).hexdigest()
    start = time.monotonic()
    d = f.run_block(dest, coord, [-90, -91], field, ct, settings["turn"], opts, tag)
    print(
        mode,
        coord,
        time.monotonic() - start,
        [(n, x["converged"]) for n, x in d["levels"].items()],
        flush=True,
    )


if __name__ == "__main__":
    run(sys.argv[1], tuple(map(int, sys.argv[2:])))
