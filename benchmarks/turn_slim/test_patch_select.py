import itertools
import unittest

from patch_select import certificate, solve


def row(i, n, bad, components=1, valid=True):
    return {
        "id": i,
        "n": n,
        "area": float(n),
        "bad": bad,
        "area_bad": bad,
        "valid": valid,
        "parts": components,
        "seams": 0,
        "length": 0.0,
        "split": 5,
        "split_length": 3.0,
    }


def small():
    return [
        row(1, 400, [300, 22, 6]),
        row(2, 200, [50, 5, 5]),
        row(3, 200, [50, 10, 1]),
        row(4, 100, [20, 5, 1]),
        row(5, 100, [30, 4, 1]),
    ]


class Selection(unittest.TestCase):
    def test_select_and_prove(self):
        nodes = small()
        r = solve(nodes)
        self.assertEqual(r["selected"], [3, 4, 5])
        self.assertEqual((r["parts"], r["seams"], r["length"]), (3, 10, 6.0))
        self.assertTrue(r["optimal"])
        self.assertEqual(certificate(nodes, r["proof"]["prices"]), r["proof"])

    def test_integer_frontier(self):
        nodes = [
            row(1, 400, [201, 5, 1]),
            row(2, 200, [0, 0, 0]),
            row(3, 200, [0, 0, 0], components=2),
        ]
        proof = certificate(nodes, [10**10, 0, 0, 0, 0, 0])
        self.assertLess(int(proof["numerator"]), 2 * int(proof["denominator"]))
        self.assertEqual(proof["lower"], 3)
        r = solve(nodes)
        self.assertEqual(r["parts"], 3)
        self.assertTrue(r["optimal"])

    def test_alternatives(self):
        nodes = small()
        nodes[1]["alternatives"] = [
            row(2, 200, [0, 0, 0], valid=False),
            row(2, 200, [65, 7, 1]),
        ]
        result = solve(nodes)
        self.assertEqual(result["selected"], [2, 3])
        self.assertEqual(result["variants"], {"2": 2, "3": 0})
        self.assertTrue(result["optimal"])
        self.assertEqual(result["parts"], 2)
        self.assertEqual(result["seams"], 5)
        self.assertEqual(result["proof"], certificate(nodes, result["proof"]["prices"]))
        nodes[0]["valid"] = False
        nodes[0]["alternatives"] = [row(1, 400, [2, 1, 0])]
        self.assertEqual(solve(nodes)["variants"], {"1": 1})

    def test_alternative_identity(self):
        for edit in ({"id": 2}, {"n": 199}, {"area": 399}, {"box": [0, 0, 2, 3]}):
            nodes = small()
            nodes[0]["box"] = [0, 0, 2, 2]
            nodes[0]["alternatives"] = [row(1, 400, [0, 0, 0]) | edit]
            with self.assertRaises(ValueError):
                solve(nodes)

    def test_conflicting_alternatives(self):
        # Each fit fails one constraint. They cannot be mixed fractionally.
        node = row(1, 400, [150, 15, 5])
        node["alternatives"] = [row(1, 400, [250, 15, 0])]
        self.assertFalse(solve([node])["selected"])

    def test_original(self):
        nodes = small()
        nodes[0].update(bad=[10, 2, 0], area_bad=[8, 2, 0])
        self.assertEqual(solve(nodes)["selected"], [1])

    def test_no_cover(self):
        nodes = small()
        nodes[0]["valid"] = False
        nodes[2]["valid"] = False
        self.assertEqual(solve(nodes)["status"], "no_valid_cover")

    def test_forced_infeasible(self):
        nodes = small()
        nodes[2]["area_bad"] = [140, 120, 110]
        result = solve(nodes)
        self.assertFalse(result["selected"])
        self.assertTrue(result["proof"]["infeasible"])

    def test_fractional_quantile(self):
        # Four samples. If the two middle errors straddle 3%, counts alone
        # cannot determine if the interpolated median is above 3%.
        r = solve([row(1, 4, [2, 0, 0])])
        self.assertFalse(r["selected"])
        self.assertFalse(r["proof"]["infeasible"])
        self.assertEqual(r["status"], "unresolved")

    def test_invalid_data(self):
        for nodes in (small()[:-1], small() + small()[:1], small()[1:]):
            with self.assertRaises(ValueError):
                solve(nodes)
        bad = small()
        bad[0]["area"] = 300
        with self.assertRaises(ValueError):
            solve(bad)
        bad = small()
        bad[0]["area_bad"] = [float("nan"), 0, 0]
        with self.assertRaises(ValueError):
            solve(bad)

    def test_tie(self):
        # Global choice compares seam edge counts and lengths.
        nodes = small()
        nodes[0]["parts"] = 3
        nodes[0]["seams"] = 8
        nodes[0]["length"] = 11.0
        nodes[0].update(bad=[0, 0, 0], area_bad=[0, 0, 0])
        self.assertEqual(solve(nodes)["selected"], [1])
        self.assertEqual(solve(nodes, secondary="length")["selected"], [3, 4, 5])

    def test_dual_never_overshoots(self):
        for a, b, c in itertools.product(range(3), repeat=3):
            nodes = small()
            prices = [a * 1000000000000, b * 1000000000, c * 1000] * 2
            proof = certificate(nodes, prices)
            self.assertLessEqual(proof["lower"], 3)
            self.assertFalse(proof["infeasible"])


if __name__ == "__main__":
    unittest.main()
