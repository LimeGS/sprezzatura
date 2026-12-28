"""Three additional original-grid interfaces adjoining the sensitivity block. Keep separate."""

import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from campaign import block, read, require, save
from metrics import compile_kernel, intersect, mesh
from overlap import root

c = (168, 9, 5)
result = {}
with tempfile.TemporaryDirectory() as td:
    lib = compile_kernel(Path(td))
    for g in ("AB", "CD"):
        src = root / ("h14" + g) / block(c)
        row = result[g] = {}
        for n in (90, 91):
            turn = src / f"turn_-0{n}"
            require(read(src / "done.json")["levels"][str(-n)]["converged"], "solver")
            p, t, _ = mesh(src, n)
            gray = np.load(turn / "ct0.npy")
            mask = np.load(turn / "sheet/mask.npy").astype(bool)
            Image.fromarray(
                np.where(mask, np.rint(gray).clip(0, 255), 0).astype("u1")
            ).save(root / f"h14-{g}{n}.png")
            for adj in ((168, 8, 5), (168, 9, 6), (169, 9, 5)):
                name = block(adj)
                path = root / "merged/pilot" / name / g / name
                for m in (n, 181 - n):
                    q, f, _ = mesh(path, m)
                    row[f"{n}-{name}-{m}"] = len(intersect(lib, p, t, q, f)[0])
        print(g, row, flush=True)
        save(root / "margin-interfaces.json", result)
