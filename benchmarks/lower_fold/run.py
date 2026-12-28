"""Replay the paired lower-fold experiment using local inputs only."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TURNS = (90, 91)


def validate(out, final, n):
    def read(folder, key):
        return json.loads((folder / f"{key}{n}.json").read_text())

    audit = read(final, "rays")
    result = read(out, "combined")
    source = read(out, "ref")["metric"]
    target = result["whole_lower"]
    fingerprint = hashlib.sha256((out / f"accepted{n}.npz").read_bytes()).hexdigest()
    if (
        audit["accepted_sha256"] != fingerprint
        or audit["veto"]
        or audit["kept"] != result["accepted"]
        or not audit["rounds"]
        or any(
            row["lost"] or row["new_ambiguous"]
            for trial in audit["rounds"]
            for row in (trial["vertex"], trial["centroid"])
        )
    ):
        raise ValueError(f"Failed final ray audit for turn -{n}")
    edge = result["accepted_check"]
    if (
        not result["accepted"]
        or edge["worsened"]
        or edge["common"] != result["accepted"]
    ):
        raise ValueError(f"Failed edge check for turn -{n}")
    for left, right in (
        (source, target),
        (result["crop"]["original"], result["crop"]["all"]),
    ):
        if (
            not left["triangles"]
            or right["flips"]
            or right["collapsed_uv"]
            or any(
                left[k] != right[k]
                for k in ("triangles", "covered_vertices", "valid_vertices", "cells")
            )
        ):
            raise ValueError(f"Failed paired coverage for turn -{n}")
    if (audit["vertices"], audit["centroids"]) != (
        result["blind"]["anchors"],
        result["crop"]["original"]["triangles"],
    ):
        raise ValueError(f"Ray set size mismatch for turn -{n}")
    angles = json.loads((out / "angles.json").read_text())[str(n)]["uncut_chords"]
    if (
        not angles["original"]["windows"]
        or len({arm["windows"] for arm in angles.values()}) != 1
    ):
        raise ValueError(f"Unpaired angle samples for turn -{n}")


def invoke(script, *paths):
    subprocess.run([sys.executable, HERE / script, *paths], check=True)


def run(base, inputs, axis, dest):
    if not __debug__:
        raise RuntimeError("Replay requires enabled assertions")
    dest.mkdir(parents=True, exist_ok=False)
    out, solutions, first, final = (
        dest / item for item in ("out", "jointout", "candidates", "final")
    )
    rays = HERE.parent / "turn_slim" / "recto_rays.cpp"
    invoke("joint.py", inputs, base, axis, solutions)
    invoke("edge_check.py", inputs, solutions, dest / "edge.json")
    invoke("experiment.py", base, out)
    invoke("refine.py", base, out)
    invoke("report.py", base, out, solutions)
    invoke("sensitivity.py", base, out, solutions)
    invoke("combine.py", base, inputs, solutions, out)
    invoke("rays.py", rays, solutions, out, first)
    invoke("combine.py", base, inputs, solutions, out, "--veto", first)
    invoke("rays.py", rays, solutions, out, final)
    for n in TURNS:
        validate(out, final, n)
    invoke("render.py", base, out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "inputs", "axis", "dest"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
