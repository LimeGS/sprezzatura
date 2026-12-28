"""Count connected chart pieces after clipping. The chart label may span multiple pieces."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from local27 import BASE, digest, read, require, save
from topology import dual


def connectivity(p, t, labels):
    e, _ = dual(t)
    e = e[labels[e[:, 0]] == labels[e[:, 1]]]
    graph = coo_matrix((np.ones(len(e), "u1"), e.T), shape=(len(t), len(t)))
    n, component = connected_components(graph, directed=False)
    mean = p[t].mean(1)
    core = ((mean >= [2560, 4576, 21504]) & (mean < [3584, 5600, 21760])).all(1)
    return {
        "labels": len(np.unique(labels)),
        "components": n,
        "in_core": len(np.unique(component[core])),
        "vertices_used": len(np.unique(t)),
        "unused": len(p) - len(np.unique(t)),
        "core_faces": int(core.sum()),
    }


if __name__ == "__main__":
    rows = {}
    for f in sorted((BASE / "ensemble").glob("*/mesh.npz")):
        meta = read(f.parent / "report.json")
        require(digest(f) == meta["outputs"]["mesh.npz"], "source")
        z = np.load(f)
        row = connectivity(z["xyz_vox"], z["tri"], z["labels"])
        require(row["labels"] == meta["charts"], "label count")
        rows[f.parent.name] = row
        print(f.parent.name, row, flush=True)
    save(BASE / "components.json", rows)
