"""Installed CLI adapter for the E2 benchmark and explicit two-environment replay."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.oracles.oracle import evaluate

SHAPE = (9, 9, 128)
IDS = ("000-000-000", "000-000-001")
# Integrated Core and CLI source bytes in the two trees pinned by replay.sh.
INSTALLED = {
    "field_store.py": "ca36f2736ed89d8160302ecb67715cf8a945f9a3825d0c3f09132110d30dbd6e",
    "winding_surface_observations.py": "b8e7d91f1de3341a7657be2a4252fa47d4a47d1a2600148b33a4434fd8b78441",
    "field_prior.py": "284b3923241a93ad00bfe04494d7a70bfa47469ed61ef364bfa9de7aa536fc25",
    "scroll.py": "a0900bda5a73f6c08b68564a4adc5f10a8181cd69397bfb957e4f83224cc7980",
    "surface_sources.py": "9e0cd663671a1d6d0ce8f35ce34db4098142f3d25a39b5043ec2b96bfd80347d",
}


def identity(reference):
    if reference is not None:
        raise ValueError("use replay.sh tiles_oracle for reference A")
    import field_store
    import winding_surface_observations
    from winding_field import field_prior, scroll, surface_sources

    hashes = {}
    for module in (
        field_store,
        winding_surface_observations,
        scroll,
        field_prior,
        surface_sources,
    ):
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(Path(sys.prefix).resolve()):
            raise ValueError(f"unexpected module: {path}")
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if hashes != INSTALLED:
        raise ValueError("unexpected installed tile source")
    return hashes


def write_field(run, values, mask, start, pitch):
    import numpy as np
    from field_store import BlockStore
    from winding_field.util import atomic_json, file_sha

    run.mkdir(parents=True)
    geometry = {
        "frame": "oracle",
        "voxel_um": 1.0,
        "sheet_step": 1.0,
        "origin_xyz": [start * pitch, 0, 0],
        "spacing_xyz": [pitch] * 3,
        "shape_zyx": list(values.shape),
    }
    with BlockStore(run / "field", values.shape, 64, {"geometry": geometry}) as store:
        for k, x in enumerate(range(0, values.shape[2], 64)):
            region = np.s_[:, :, x : x + 64]
            store.commit(
                (0, 0, k), values[region].copy(), {}, observed=mask[region].copy()
            )
    sha = file_sha(run / "field/CHECKPOINT.json")
    atomic_json(run / "FIELD.json", {"geometry": geometry, "checkpoint_sha256": sha})
    return geometry, sha


def check_views(values, stored, observed, mask):
    def view(array):
        return {
            "shape": array.shape,
            "dtype": str(array.dtype),
            "data": array.ravel().tolist(),
        }

    partial = view(observed)
    if observed.shape == SHAPE:
        partial["data"][(9 + 1) * 128 + 59] = None
    evaluate(
        "views",
        values=view(values),
        stored=view(stored),
        observed=partial,
        mask=view(mask),
    )


def check_seams(report, field_worst, count, p95):
    evaluate("seams", report=report, worst=field_worst, count=count, p95=p95)


def compare(before, after):
    evaluate("tiles", before=before, after=after)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-cli", required=True)
    parser.add_argument("--reference-python", required=True)
    parser.parse_args()
    replay = Path(__file__).with_name("replay.sh")
    raise SystemExit(
        subprocess.call(
            ["bash", replay, "tiles_oracle", *sys.argv[1:]],
            env=dict(os.environ, ORACLE_PYTHON=sys.executable),
        )
    )
