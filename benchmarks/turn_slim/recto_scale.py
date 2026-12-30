"""Measure minimax global rescaling as a diagnostic. Keep the original output."""

import argparse
import json
from pathlib import Path

import numpy as np
from recto_recheck import metric
from recto_turn import read


def control(base, source_uv, fit):
    x = read(base.with_suffix(".pos"), 3)
    n = read(base.with_suffix(".rays"), 6)
    t = read(base.with_suffix(".tri"), 3, "<i4")
    u0 = read(source_uv, 2)
    shift = np.load(fit / "shift.npy")
    m = json.loads((fit / "recheck.json").read_text())["svd"]
    scale = 2 / (m["min_stretch"] + m["max_stretch"])
    _, result = metric(x, n, t, scale * (u0 + shift[:, 1:]), shift)
    np.testing.assert_allclose(
        result["maximum"], 1 - scale * m["min_stretch"], atol=1e-8
    )
    return {"scale": scale, "diagnostic": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "source_uv", "fit"):
        parser.add_argument(key, type=Path)
    print(json.dumps(control(**vars(parser.parse_args())), indent=2, allow_nan=False))
