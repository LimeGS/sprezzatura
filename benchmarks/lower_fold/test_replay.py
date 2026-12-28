import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from run import validate
from sensitivity import effects


class ReplayTest(unittest.TestCase):
    def test_offset_does_not_reduce_spread(self):
        a = np.array([0.1, 0.25, 0.30, -0.20])
        angles = np.column_stack([a, a + np.pi / 2])
        res = effects({"original": angles, "all": angles + 0.17}, np.arange(4))
        self.assertAlmostEqual(res["change_deg"], 0)
        self.assertEqual(res["parent_blocks"], 4)

    def test_reject_stale_patch_or_lost_ray(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)

            def store(name, value):
                (p / f"{name}90.json").write_text(json.dumps(value))

            patch = p / "accepted90.npz"
            patch.write_bytes(b"test")
            row = {"lost": 0, "new_ambiguous": 0}
            rays = {
                "accepted_sha256": hashlib.sha256(patch.read_bytes()).hexdigest(),
                "veto": 0,
                "kept": 1,
                "rounds": [{"vertex": row, "centroid": row}],
                "vertices": 4,
                "centroids": 2,
            }
            metric = {
                "triangles": 2,
                "cells": 1,
                "covered_vertices": 4,
                "valid_vertices": 4,
                "flips": 0,
                "collapsed_uv": 0,
            }
            store("ref", {"metric": metric})
            store(
                "combined",
                {
                    "whole_lower": metric,
                    "crop": {"original": metric, "all": metric},
                    "accepted": 1,
                    "accepted_check": {"common": 1, "worsened": 0},
                    "blind": {"anchors": 4},
                },
            )
            store("rays", rays)
            (p / "angles.json").write_text(
                json.dumps(
                    {
                        "90": {
                            "uncut_chords": {
                                "original": {"windows": 1},
                                "HV_refined_cuts": {"windows": 1},
                            }
                        }
                    }
                )
            )
            validate(p, p, 90)
            row["lost"] = 1
            store("rays", rays)
            with self.assertRaises(ValueError):
                validate(p, p, 90)
            row["lost"] = 0
            store("rays", rays)
            patch.write_bytes(b"modified")
            with self.assertRaises(ValueError):
                validate(p, p, 90)
