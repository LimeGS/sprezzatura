"""Positive-control chart and two adversarial charts."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from sweep import check

with TemporaryDirectory(dir=".") as td:
    p = Path(td) / "ring.npz"
    for span, flip, expected in [(1.8, False, 0), (2.1, False, -6), (1.8, True, -4)]:
        theta = np.linspace(0, span * np.pi, 101)
        u = np.column_stack([np.cos(theta), np.sin(theta)])
        v = np.stack([u * 2, u], axis=1)
        if flip:
            v[31] = v[31, ::-1]
        np.savez(
            p,
            segments=np.array([[0, 0, 0, 100]]),
            offsets=np.array([0, 202]),
            uv_um=v.reshape(-1, 2),
        )
        try:
            report = check(p)
        except ValueError as e:
            assert expected and f"code {expected}," in str(e)
            print("rejected", expected)
        else:
            assert expected == 0
            print("accepted", expected)
