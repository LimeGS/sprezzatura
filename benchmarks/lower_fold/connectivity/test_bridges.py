import unittest

import numpy as np

if __package__:
    from . import bridges as b
else:
    import bridges as b


class TestBridge(unittest.TestCase):
    def test_profile(self):
        v = np.zeros((27, 27, 27), dtype="u1")
        v[4:10] = 140
        v[17:23] = 160
        case = b.profiles(v)
        self.assertEqual(case["paired"], 81)
        self.assertEqual(case["median_dark_run_vox"], 7)
        v[10:17] = 100
        self.assertEqual(b.profiles(v)["paired"], 0)

    def test_diagonal_join(self):
        v = np.zeros((27, 27, 27), dtype="u1")
        v[:13] = 140
        v[14:] = 120
        points = np.array([[0, 0, -5], [0, 0, 5]])
        self.assertTrue(b.components(v, points, 80)["separate"])
        v[13, 0, 0] = 90
        self.assertFalse(b.components(v, points, 80)["separate"])
        self.assertTrue(b.components(v, points, 100)["separate"])
