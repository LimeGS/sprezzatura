"""Offline dataset integrity and split tests."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import quant_dataset as dataset


class CohortTests(unittest.TestCase):
    def test_campaign(self):
        for side in (32, 64, 96, 128, 192):
            rows = dataset.plan(side)
            self.assertEqual(rows, dataset.plan(side))
            self.assertEqual(
                Counter(r["split"] for r in rows),
                {"calibration": 128, "search": 64, "validation": 64},
            )
            dataset.check_geometry(side, rows)
            dataset.check_geometry(side, dataset.plan(side, pilot=True))

    def test_rejects_overlap_and_missing_split(self):
        rows = dataset.plan(64, pilot=True)
        with self.assertRaisesRegex(ValueError, "three splits"):
            dataset.check_geometry(64, rows[:-1])
        rows[1]["origin_zyx"] = [x + 63 for x in rows[0]["origin_zyx"]]
        with self.assertRaisesRegex(ValueError, "overlap"):
            dataset.check_geometry(64, rows)
        rows[1]["origin_zyx"][0] += 1
        dataset.check_geometry(64, rows)

    def test_chunk_assembly(self):
        import sys

        import numpy as np

        class Decoder:
            @staticmethod
            def decode(data):
                return bytes([data[-1]]) * 128**3

        def fake(key):
            z, y, x = map(int, key.split("/"))
            return (
                bytes(4)
                + (128**3).to_bytes(4, "little")
                + bytes(8)
                + bytes([4 * z + 2 * y + x])
            )

        with (
            patch.dict(
                sys.modules, {"numcodecs": type("Package", (), {"Blosc": Decoder})}
            ),
            patch.object(dataset, "fetch", side_effect=fake),
        ):
            raw = dataset.get_cube([16, 32, 48], 192)
        cube = np.frombuffer(raw, "u1").reshape((192,) * 3)
        z, y, x = np.ogrid[:192, :192, :192]
        expected = 4 * (z >= 112) + 2 * (y >= 96) + (x >= 80)
        self.assertTrue(np.array_equal(cube, expected))

    def test_readback_hash_size_and_labels(self):
        meta = {
            "chunks": [128] * 3,
            "dtype": "|u1",
            "compressor": {"id": "blosc"},
            "filters": None,
            "order": "C",
            "dimension_separator": "/",
            "shape": [15000] * 3,
        }
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "cohort"
            rows = dataset.plan(32, True)
            rows[1]["label"] = "crack"
            with (
                patch.object(dataset, "fetch", return_value=json.dumps(meta)),
                patch.object(
                    dataset,
                    "get_cube",
                    side_effect=[bytes([i]) * 32**3 for i in range(3)],
                ),
            ):
                manifest = dataset.build(destination, 32, rows, 1)
                with self.assertRaises(FileExistsError):
                    dataset.build(destination, 32, rows, 1)
            windows = dataset.load_manifest(manifest)["windows"]
            self.assertEqual(windows[1]["label"], "crack")
            data = Path(windows[0]["path"])
            self.assertTrue(data.is_absolute())
            data.write_bytes(Path(windows[1]["path"]).read_bytes())
            copy = json.loads(manifest.read_text())
            copy["windows"][0]["sha256"] = windows[1]["sha256"]
            manifest.write_text(json.dumps(copy))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                dataset.load_manifest(manifest)
            data.write_bytes(b"c" * 32**3)
            with self.assertRaisesRegex(ValueError, "digest"):
                dataset.load_manifest(manifest)
            data.write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "size"):
                dataset.load_manifest(manifest)


if __name__ == "__main__":
    unittest.main()
