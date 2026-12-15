import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench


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

    def test_occupied_counts_boxes_above_air(self):
        with tempfile.TemporaryDirectory() as tmp:
            low = np.zeros((4, 4, 4), np.uint8)
            low[:2, :2, :2] = 9
            np.save(Path(tmp) / "low.npy", low)
            # Level-0 shape 8 per axis, boxes of 4 samples = 2 low samples.
            self.assertEqual(
                bench.occupied(Path(tmp) / "low.npy", 0, 4, (8, 8, 8)), 1 / 8
            )

    def test_crop_rejects_a_crop_outside_the_scan(self):
        self.assertEqual(
            bench.crop((100, 100, 100), 50, None), ([25, 25, 25], [75, 75, 75])
        )
        with self.assertRaises(SystemExit):
            bench.crop((100, 100, 100), 50, "80,0,0")


if __name__ == "__main__":
    unittest.main()
