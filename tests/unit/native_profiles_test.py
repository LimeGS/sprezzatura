import unittest
from pathlib import Path

from tools.qualification.native_profiles import initialized


class NativeProfiles(unittest.TestCase):
    def setUp(self):
        self.binary = Path("/demo/sprezzatura")
        self.trace = (
            "  31:\tcalling init: /lib/libc.so.6\n"
            f"  31:\ttransferring control: {self.binary}\n"
        )

    def test_counts_loaded_objects_once_including_late_loads(self):
        trace = self.trace + "  31:\tfile=libpython.so [0]; needed by missing\n"
        trace += "  31:\tcalling init: /lib/libzstd.so.1\n" * 2
        self.assertEqual(
            initialized(trace, self.binary, False), {"libc.so.6", "libzstd.so.1"}
        )

    def test_rejects_wrong_or_incomplete_trace(self):
        for trace in ("", self.trace * 2, self.trace.replace("/demo", "/other")):
            with self.assertRaises(ValueError):
                initialized(trace, self.binary, False)

    def test_rejects_external_runtimes_even_after_transfer(self):
        for library in ("libpython3.12.so", "libtorch_cpu.so", "libcupy.so"):
            for worker in (True, False):
                with self.assertRaisesRegex(ValueError, "unexpected dependency"):
                    initialized(
                        self.trace + f"calling init: /lib/{library}\n",
                        self.binary,
                        worker,
                    )
        gpu = self.trace + "calling init: /lib/libcudart.so.13\n"
        with self.assertRaisesRegex(ValueError, "unexpected dependency"):
            initialized(gpu, self.binary, False)
        self.assertIn("libcudart.so.13", initialized(gpu, self.binary, True))
