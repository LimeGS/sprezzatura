"""Test whether collision triangles have a local, connected alternative among original UV hits."""

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from campaign import read, require, save
from metrics import compile_kernel, intersect, mesh
from overlap import b, root

z = np.load(root / "layers-CD90.npz")
off = z["offsets"]
samples = z["sample_xyz_vox"]
cid = z["source_face"]
t = z["tri"]
br = np.load(root / "bridges-CD.npz")
src = root.parent / "merged/pilot" / b / "CD" / b
tri = np.load(root / "overlap-CD.npz")["bridge_tri"]
uniq, idx, inv = np.unique(br["ids"][:, 0], return_index=True, return_inverse=True)
out = []
ids = []
first = []
for j, k in enumerate(idx):
    corners = tri[k]
    first.append(samples[off[corners]])
    choices = []
    for pick in product(*(range(off[v], off[v + 1]) for v in corners)):
        xyz = samples[list(pick)]
        faces = cid[list(pick)]
        verts = t[faces]
        links = sum(len(set(verts[i]) & set(verts[(i + 1) % 3])) >= 2 for i in range(3))
        span = float(np.linalg.norm(xyz - np.roll(xyz, 1, axis=0), axis=1).max())
        if links >= 2:
            choices.append((span, pick))
    if choices:
        out.append(samples[list(min(choices)[1])])
        ids.append(j)
with TemporaryDirectory() as tmp:
    lib = compile_kernel(Path(tmp))
    q, f = mesh(src, 91)[:2]

    def hits(x):
        p = np.array(x).reshape(-1, 3).copy()
        a = np.arange(len(p), dtype="i4").reshape(-1, 3)
        return len(intersect(lib, p, a, q, f)[0])

    result = {
        "affected_faces": len(uniq),
        "pairs": len(idx[inv]),
        "faces_with_choice": len(ids),
        "pairs_with_choice": int(np.isin(inv, ids).sum()),
        "original_first_preimage_pairs": hits(np.array(first)[ids]),
        "alternative_pairs": hits(out),
    }
    ex = read(root / "example.json")
    j = int(inv[ex["index"]])
    require(j in ids, "example")
    result.update(
        example_faces=ex["faces_0"],
        first_hits=hits([first[j]]),
        contiguous_hits=hits([out[ids.index(j)]]),
    )
    save(root / "local-trace.json", result)
    print(result)
