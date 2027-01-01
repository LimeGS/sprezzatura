"""Run with Python 3.12 and the isolated benchmark dependencies."""

import csv
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import audit
import controls
import dataset
import numpy as np
import wsm
from detector import KEEP, REVIEW, UNKNOWN, Scores, classify, score_window


class CurationTests(unittest.TestCase):
    def test_pins_and_registered_cube(self):
        with TemporaryDirectory() as d, patch.object(wsm, "SIDE", 32):
            root = Path(d)
            with Path(dataset.__file__).with_name("dataset004.csv").open() as f:
                first = next(csv.DictReader(f))
            (root / "ct").mkdir()
            bad = root / "ct" / first["ct"]
            bad.write_bytes(b"not the source CT")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                next(dataset.cases(root))

            ct = root / "s1_00010_00020_00030_256_0000.tif"
            volume = np.full((256,) * 3, 80, np.uint8)
            volume[0::8, 0::8, 0::16] = 120
            volume[128, 128, :] = 180
            volume[128, 128, 125:131] = 30
            dataset.tifffile.imwrite(ct, volume)
            nml = root / "test.nml"
            nml.write_text(
                '<things><parameters><scale unit="micrometer" x="7.91" y="7.91" z="7.91"/>'
                '<userBoundingBox name="Full Cube" width="256" height="256" depth="256" topLeftZ="10" topLeftY="20" topLeftX="30"/>'
                '</parameters><thing id="12"><nodes><node id="5" x="50" y="148" z="138"/>'
                '<node id="6" x="262" y="148" z="138"/></nodes><edges><edge source="5" target="6"/></edges></thing></things>'
            )
            h = dataset.digest(ct)
            np.savez(
                root / (ct.stem + "-0.npz"),
                band=np.ones((32,) * 3),
                phase=(np.indices((32,) * 3)[2] >= 16).astype(float),
                source="ct_only",
                ct_sha256=h,
                wsm_sha256=wsm.PIN,
                width=256,
                origin=(0, 0, 0),
            )
            row, events, trials, _ = audit.score_cube(ct, nml, h, root, root)
            summary = audit.aggregate([row], trials)
            self.assertIsNone(summary["physical_confirmation"])
            self.assertAlmostEqual(row["in_box_um"], 212 * dataset.UM)
            self.assertAlmostEqual(
                row["in_box_um"],
                sum(row[k + "_um"] for k in ("keep", "review", "unknown")),
            )
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["tree_id"], 12)
            self.assertAlmostEqual(events[0]["z"], 138.0)
            nml.write_text(nml.read_text().replace('topLeftX="30"', 'topLeftX="31"'))
            with self.assertRaisesRegex(ValueError, "unregistered"):
                dataset.read(ct, nml)

    def test_clipping_and_degree(self):
        tree = ET.Element("thing", id="9")
        for i, (x, y) in enumerate([(-10, 3), (3, 3), (3, 3), (14, 3), (3, 8), (1, 8)]):
            ET.SubElement(tree, "node", id=str(i), x=str(x), y=str(y), z="2")
        for u, v in [(1, 0), (2, 1), (2, 3), (1, 4), (5, 3)]:
            ET.SubElement(tree, "edge", source=str(u), target=str(v))
        stats = {"branches": 0, "zero_links": 0, "source_um": 0.0}
        chains = list(dataset.paths(tree, np.zeros(3), 10, stats))
        self.assertEqual(
            (stats["branches"], stats["zero_links"], len(chains)), (1, 1, 4)
        )
        self.assertEqual(sorted(c.edges.size for c in chains), [2] * 4)
        for c in chains:
            pos, nodes, step = dataset.resample(c)
            self.assertAlmostEqual(
                len(pos) * step, np.linalg.norm(c.points[1] - c.points[0])
            )
            self.assertTrue(((pos >= 0) & (pos <= 9)).all())
            self.assertEqual(len(nodes), len(pos))

    def test_phase_ct_support_and_reversal(self):
        phase = (np.arange(101) > 49).astype(float)
        ct = np.ones_like(phase)
        band = ct.copy()
        self.assertFalse(classify(score_window(phase, band, ct))[1][0][1])
        ct[48:53] = -2
        status, hits = classify(score_window(phase, band, ct))
        self.assertEqual([high for _, high in hits], [True])
        rev, rev_hits = classify(score_window(14 - phase[::-1], band, ct[::-1]))
        np.testing.assert_array_equal(status, rev[::-1])
        self.assertEqual(len(rev_hits), 1)
        self.assertGreater(np.count_nonzero(status == KEEP), 0)
        self.assertEqual(status[0], UNKNOWN)
        self.assertEqual(status[50], REVIEW)
        for missing in (np.zeros_like(band),):
            flags, hits = classify(score_window(phase, missing, ct))
            self.assertFalse(hits)
            self.assertTrue((flags == UNKNOWN).all())
        phase[49] = np.nan
        self.assertFalse(classify(score_window(phase, band, ct))[1])

    def test_unrelated_tile_gauges_and_short_chains(self):
        x = np.arange(80)
        points = np.array([x + 216, np.ones(80) * 120, np.ones(80) * 150]).T
        owner = audit.owners(points, 512)
        scores = Scores.empty(80)
        for tile in (0, 4):
            centres = x[(x >= 16) & (x < 64) & (owner == tile)]
            scores.evaluate(
                centres, np.full(80, 200 * tile), np.ones(80), np.ones(80), tile
            )
        status, hits = classify(scores)
        self.assertFalse(hits)
        self.assertEqual((status == KEEP).sum(), 48)
        short = np.ones(32)
        self.assertTrue(
            (classify(score_window(short, short, short))[0] == UNKNOWN).all()
        )

    def test_wrong_provenance_and_grid_centres(self):
        with TemporaryDirectory() as d, patch.object(wsm, "SIDE", 4):
            f = Path(d) / "volume.npz"
            meta = {
                "band": np.ones((4,) * 3),
                "phase": np.indices((4,) * 3)[2].astype("f"),
                "source": "ct_only",
                "wsm_sha256": wsm.PIN,
                "ct_sha256": "abc",
                "origin": (0, 0, 0),
                "width": 8,
            }
            np.savez(f, **meta)
            b, p = wsm.tile(f, (0, 0, 0), 8, "abc")
            strength, values = wsm.sample_local(
                np.array([[0.5, 0.5, 2.5], [6.5, 6.5, 5.5], [0, 0, 0]]),
                (0, 0, 0),
                8,
                b,
                p,
            )
            np.testing.assert_allclose(values, [1, 2.5, np.nan], equal_nan=True)
            self.assertEqual(strength[-1], 0)
            for wrong in (
                {"source": "wsm_fibres"},
                {"ct_sha256": "wrong"},
                {"origin": (0, 1, 0)},
                {"wsm_sha256": "wrong"},
                {"width": 7},
            ):
                np.savez(f, **(meta | wrong))
                with self.assertRaises(ValueError):
                    wsm.tile(f, (0, 0, 0), 8, "abc")

    def test_paired_support(self):
        cases = []
        for i in range(3):
            for kind in ("switched", "original"):
                cases.append(
                    {
                        "cube": "test",
                        "first_index": i,
                        "second_index": 4,
                        "kind": kind,
                        "tile": int(i == 1 and kind == "original"),
                        "assessed": int(i != 2 or kind == "original"),
                        "alert": int(kind == "switched"),
                        "priority": 0,
                    }
                )
        paired = controls.paired(cases)
        self.assertEqual(
            [paired[k] for k in ("n", "different_tile", "unsupported")], [1, 1, 1]
        )
        self.assertEqual(paired["switched"]["alert"], 1)
        with self.assertRaises(ValueError):
            controls.paired(cases[:-1])

    def test_3d_bridge_control(self):
        _z, y, _x = np.indices((64,) * 3)
        field = (y - 24) / 12
        ct = np.where((y == 24) | (y == 36), 2.0, -1.0)
        path = np.column_stack([np.full(60, 32.0), np.full(60, 24.0), np.arange(60)])
        points = np.vstack([path, path[::-1] + [0, 12, 0]])
        offsets = np.array([0, 60, 120])
        self.assertEqual(controls.pairs(points, offsets, np.array([10, 10])), [])
        pair = controls.pairs(points, offsets, np.array([10, 20]))[0]
        switched, original = controls.trial(points, *pair)
        with patch.object(wsm, "SIDE", 64):
            args = (ct, 0.0, 1.0, (0, 0, 0), 64, np.ones_like(ct), field)
            self.assertEqual(controls.measure(switched, *args), (True, True, True))
            self.assertEqual(controls.measure(original, *args), (True, False, False))


if __name__ == "__main__":
    unittest.main()
