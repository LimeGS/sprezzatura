import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.repo import bench


class BenchTest(unittest.TestCase):
    def test_stage_seconds_pairs_start_and_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "events.jsonl"
            events = [
                {"event": "stage.start", "stage": "prepare", "elapsed_s": 1.0},
                {"event": "stage.end", "stage": "prepare", "elapsed_s": 3.5},
                {"event": "stage.start", "stage": "field", "elapsed_s": 3.5},
                {"event": "stage.end", "stage": "field", "elapsed_s": 10.0},
            ]
            log.write_text("".join(json.dumps(e) + "\n" for e in events))
            self.assertEqual(bench.stage_seconds(log), {"prepare": 2.5, "field": 6.5})

    def test_crop_rejects_a_crop_outside_the_scan(self):
        self.assertEqual(
            bench.crop((100, 100, 100), 50, None), ([25, 25, 25], [75, 75, 75])
        )
        with self.assertRaises(SystemExit):
            bench.crop((100, 100, 100), 50, "80,0,0")

    def test_without_air_level_the_measured_band_applies(self):
        a = SimpleNamespace(occupied=None, air_level=None, air=0)
        band = bench.band(a, (10, 10, 10))
        self.assertEqual(band["source"], "measured scrolls")
        values = [band[k] for k in bench.KEYS]
        self.assertEqual(values, sorted(values))
        scaled = bench.banded(1000.0, band)
        self.assertEqual(scaled["mean"], round(1000.0 * band["mean"], 1))

    def test_an_explicit_share_replaces_the_band(self):
        a = SimpleNamespace(occupied=0.4, air_level=None, air=0)
        self.assertEqual(
            bench.banded(10.0, bench.band(a, None)),
            dict.fromkeys(bench.KEYS, 4.0),
        )


if __name__ == "__main__":
    unittest.main()
