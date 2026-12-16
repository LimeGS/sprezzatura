"""Compute directed axial supervision on the CPU before host to GPU transfer."""

import numpy as np
import torch
from torch.utils.data import default_collate


def edges(row):
    shape = row["instances"].shape
    run, parent, family, valid = [
        row[k].numpy().reshape(-1)
        for k in ("instances", "parent", "semantic", "direction_valid")
    ]
    ix = np.flatnonzero(run)
    ix = ix[parent[ix] > 0]
    coords = np.unravel_index(ix, shape)
    strides = (shape[1] * shape[2], shape[2], 1)
    indices = []
    tags = []
    for channel in range(6):
        axis = channel % 3
        step = 1 if channel < 3 else 4
        delta = strides[axis] * step
        a = ix[coords[axis] < shape[axis] - step]
        b = a + delta
        known = (run[b] > 0) & (parent[b] > 0)
        yes = known & (run[a] == run[b]) & (parent[a] == parent[b])
        # Different families AND different parents, away from endpoints.
        opposite = ((family[a] == 1) & (family[b] == 2)) | (
            (family[a] == 2) & (family[b] == 1)
        )
        no = (family[b] == 0) | (
            known
            & (run[a] != run[b])
            & (parent[a] != parent[b])
            & opposite
            & valid[a]
            & valid[b]
        )
        # Background -> axis pairs are anchored at the lower voxel as well.
        lower = ix[coords[axis] >= step] - delta
        reverse = lower[family[lower] == 0]
        base = channel * run.size
        indices.extend((base + a[yes], base + a[no], base + reverse))
        tags.extend(
            (np.ones(yes.sum(), np.int8), -np.ones(no.sum() + len(reverse), np.int8))
        )
    return torch.from_numpy(np.concatenate(indices)), torch.from_numpy(
        np.concatenate(tags)
    )


def collate(samples):
    result = default_collate(
        [
            {k: v for k, v in row.items() if k not in ("parent", "instances")}
            for row in samples
        ]
    )
    pairs = [edges(row) for row in samples]
    for j, key in enumerate(("edge_index", "edge_sign")):
        result[key] = torch.nn.utils.rnn.pad_sequence(
            [p[j] for p in pairs], batch_first=True
        )
    return result
