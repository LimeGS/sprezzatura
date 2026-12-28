"""Check PHerc1447 alignment, half-open endpoints and chunk integrity."""

import tempfile
import unittest
from pathlib import Path

import google_crc32c
import numpy as np

if __package__:
    from . import stage
else:
    import stage


class StageTest(unittest.TestCase):
    def test_bounds(self):
        np.testing.assert_array_equal(stage.CT_HI - stage.CT_LO, [1152, 1024, 640])
        np.testing.assert_array_equal(stage.W_LO, [10367, 1999, 1407])
        np.testing.assert_array_equal(stage.W_HI, [10945, 2513, 1729])
        np.testing.assert_array_equal(stage.W_LO * 2 + stage.SHIFT, stage.CT_LO - 2)
        np.testing.assert_array_equal((stage.W_HI - 1) * 2 + stage.SHIFT, stage.CT_HI)

    def test_no_gaps(self):
        lo, hi, d = np.array([2, 1, 3]), np.array([12, 7, 9]), np.array([3, 4, 5])
        result = np.zeros(tuple(hi - lo), dtype=np.int32)
        for coord in stage.keys(lo, hi, d):
            src, dst = stage.spans(coord, lo, hi, d)
            result[dst] += np.ones(tuple(d), dtype=np.int32)[src]
        np.testing.assert_array_equal(result, 1)
        self.assertEqual(len(stage.keys(stage.CT_LO, stage.CT_HI, stage.CT_D)), 360)
        self.assertEqual(len(stage.keys(stage.W_LO, stage.W_HI, stage.W_D)), 66)

    def test_memmap_header_roundtrip(self):
        with tempfile.TemporaryDirectory(dir=".") as root:
            path = Path(root) / "tmp.npy"
            mem = stage.create_output(
                path, np.array([2, 3, 4]), np.array([4, 6, 8]), "<f4"
            )
            mem[:] = 1.25
            mem.flush()
            del mem
            loaded = np.load(path, mmap_mode="r")
            self.assertEqual(loaded.shape, (2, 3, 4))
            self.assertEqual(loaded.dtype, np.dtype("<f4"))
            np.testing.assert_array_equal(loaded, 1.25)

    def test_payload_pin(self):
        arr = np.array([1, 2, 3], dtype="u1")
        self.assertEqual(stage.sha(arr), stage.sha(arr.tobytes()))
        with self.assertRaisesRegex(ValueError, "payload"):
            stage.check_payload("ct", arr)

    def test_index(self):
        raw = np.arange(256, dtype="<u8").tobytes()
        valid = raw + google_crc32c.value(raw).to_bytes(4, "little")
        self.assertEqual(stage.index(valid)[1, 7, 7, 1], 255)
        with self.assertRaises(ValueError):
            stage.index(valid[:-1] + bytes([valid[-1] ^ 1]))
        with self.assertRaises(ValueError):
            stage.index(valid[:-5])
