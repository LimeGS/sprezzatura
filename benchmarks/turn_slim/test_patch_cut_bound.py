import math
import unittest

from patch_cut_bound import edge_bound
from test_patch_select import row, small


class EdgeProof(unittest.TestCase):
    def test_no_cheaper(self):
        tree = list(reversed(small()))
        proof = edge_bound(tree, 3, 10)
        self.assertTrue(proof["cheaper_excluded"])
        self.assertEqual(proof["fewer_parts"]["min_bad_percent"], 1.5)
        self.assertIsNone(proof["same_parts_fewer_edges"]["min_bad_percent"])

    def test_threshold_exact(self):
        tree = small()
        extra = row(1, 400, [25, 10, 4], components=3)
        tree[0]["alternatives"] = [extra]
        proof = edge_bound(tree, 3, 10)
        self.assertFalse(proof["cheaper_excluded"])
        self.assertEqual(proof["same_parts_fewer_edges"]["exact_percent"], "1")
        extra["area_bad"] = [25, 10, math.nextafter(4.0, math.inf)]
        self.assertTrue(edge_bound(tree, 3, 10)["cheaper_excluded"])

    def test_alternative_pareto(self):
        tree = small()
        extra = row(2, 200, [15, 8, 2]) | {"seams": 6}
        tree[1]["alternatives"] = [extra, extra | {"seams": 5, "area_bad": [15, 8, 4]}]
        self.assertTrue(edge_bound(tree, 2, 11)["cheaper_excluded"])
        self.assertFalse(edge_bound(tree, 2, 12)["cheaper_excluded"])
        self.assertFalse(edge_bound(tree, 3, 10)["cheaper_excluded"])
        extra["valid"] = False
        self.assertTrue(edge_bound(tree, 3, 10)["cheaper_excluded"])
