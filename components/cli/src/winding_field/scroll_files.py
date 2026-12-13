"""Shared scroll file contracts and tile boundaries."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


PLAN_SCHEMA = "winding-scroll-plan-v1"
MERGE_SCHEMA = "winding-scroll-merge-v1"
JOINS = ("overlap", "coarse", "none")
FIELD_CHUNK = 64
# Overlaps need not fill whole chunks: the merge reads tiles at any node offset. 32 nodes
# per side (1.1 mm at 34.56 um) joined a 22 mm PHerc0175A box to 0.14 sheets (median)
# with only 32 shared nodes in all; 64 costs ~1.7x the node solves of 32.
OVERLAP_STEP = 16
DEFAULT_OVERLAP = 32
SEAM_BINS = np.concatenate([np.linspace(0.0, 1.0, 1001), [2.0, 4.0, np.inf]])


def _json(path):
    return json.loads(Path(path).read_bytes())
