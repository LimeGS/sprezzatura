import unittest

import numpy as np

if __package__:
    from . import extent
else:
    import extent


class TestExtent(unittest.TestCase):
    def test_groups(self):
        a = ((0, 0), (1, 0), (0, 1))
        b = ((1, 1), (0, 1), (1, 0))
        c = ((2, 1), (1, 1), (2, 0))
        p = extent.groups([(a, a), (b, a), (b, b), (c, b)])
        self.assertEqual(p[0], p[2])
        self.assertNotEqual(p[0], p[3])

    def test_remove_duplicate_only_if_coordinates_match(self):
        xyz = np.ones((1, 3, 3), float)
        src = {
            "xyz90": xyz,
            "xyz91": xyz,
            "uv90": xyz[:, :, :2],
            "uv91": xyz[:, :, :2],
            "xyz": np.ones((1, 3)),
            "level": np.array([-90]),
            "ct": np.array([80]),
            "ct90": np.ones((1, 3)) * 80,
            "ct91": np.ones((1, 3)) * 80,
        }
        self.assertEqual(extent.combine(src, src)["unique_pairs"], 1)
        with self.assertRaises(ValueError):
            extent.combine(src, {**src, "xyz90": xyz + 1})
