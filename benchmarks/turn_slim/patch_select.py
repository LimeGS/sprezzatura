"""Minimize the number of connected patches in a fixed binary candidate tree.

A chosen node owns all faces below it. Otherwise split the node and use
both children. This is a conditional bound on the supplied embeddings.
Each node can provide a list of additional UV fits in "alternatives".
Index 0 selects the node itself, index j+1 selects alternatives[j].
The alternatives must refer to the same box, faces and surface area.
Alternate UV maps and partitions outside the tree need a new analysis.

The six global budgets count faces and physical area above 3%, 10%, 20%.
Interpolated quantiles can be underdetermined from counts. Use a sufficient
count bound for accepting and a necessary bound for excluding. The final
mesh must also pass an independent geometric and physical audit.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix, csr_matrix, hstack

QUANTILES = (50, 95, 99)
TICKS = 10**8
PRICE = 10**12


def _integer(value, minimum=0):
    if not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError("Expected an integer in range")
    return int(value)


def _mass(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("Expected finite, nonnegative mass")
    return value


def _fits(row):
    yield row
    for extra in row.get("alternatives", ()):
        if "alternatives" in extra:
            raise ValueError("Nested alternatives")
        if (
            extra.get("id", row["id"]) != row["id"]
            or extra.get("n", row["n"]) != row["n"]
        ):
            raise ValueError("Different node ID or face count")
        if not math.isclose(extra.get("area", row["area"]), row["area"], rel_tol=1e-8):
            raise ValueError("Different variant area")
        if "box" in row and extra.get("box", row["box"]) != row["box"]:
            raise ValueError("Different variant box")
        if (
            extra.get("valid", row.get("valid", True))
            and not {"bad", "area_bad"} <= extra.keys()
        ):
            raise ValueError("Missing alternative statistics")
        yield row | extra


def _parse(nodes):
    rows = {_integer(x["id"], 1): x for x in nodes}
    if len(rows) != len(nodes) or 1 not in rows:
        raise ValueError("Expect one root and unique IDs")
    for i, row in rows.items():
        n = _integer(row["n"], 1)
        a = _mass(row["area"])
        if (
            not a
            or (i != 1 and i // 2 not in rows)
            or (2 * i in rows) != (2 * i + 1 in rows)
        ):
            raise ValueError("Missing node or invalid area")
        if 2 * i in rows:
            left, right = rows[2 * i], rows[2 * i + 1]
            if left["n"] + right["n"] != n or not math.isclose(
                left["area"] + right["area"], a, rel_tol=1e-8
            ):
                raise ValueError("Area or count not conserved")
            _integer(row["split"])
            _mass(row["split_length"])
        for fit in _fits(row):
            if not fit.get("valid", True):
                continue
            if _integer(fit["parts"], 1) > n:
                raise ValueError("More patches than triangles")
            _integer(fit["seams"])
            _mass(fit["length"])
            for key, limit, check in [
                ("bad", n, _integer),
                ("area_bad", a * (1 + 1e-9), _mass),
            ]:
                vec = [check(v) for v in fit[key]]
                if len(vec) != 3 or not limit >= vec[0] >= vec[1] >= vec[2]:
                    raise ValueError("Expected three nested exceedance masses")
    return dict(sorted(rows.items()))


def _budgets(n, necessary):
    # The linear quantile interpolates between the two adjacent order
    # statistics at q*(N-1). Use integer arithmetic for their ranks.
    return [n - 1 - ((n - 1) * q + (0 if necessary else 99)) // 100 for q in QUANTILES]


def _ticks(mass, total, n):
    # Round down the exact dyadic ratio to relax each burden outward.
    p, q = float(mass).as_integer_ratio()
    a, b = float(total).as_integer_ratio()
    return (p * b * n * TICKS) // (q * a)


def _frontier(rows, burdens, budget, cap):
    """Bound integral counts by retaining nondominated (parts, mass) pairs.

    The paired resource is one weighted sum of six nonnegative burdens.
    There is no interpolation between different integer patch counts.
    """
    fronts = {}
    for i in reversed(rows):
        costs = {}
        for p, burden in burdens[i]:
            if p <= cap and burden < costs.get(p, budget + 1):
                costs[p] = burden
        a = fronts.pop(2 * i, {})
        b = fronts.pop(2 * i + 1, {})
        for j, x in a.items():
            for k, y in b.items():
                if j + k > cap:
                    break
                if x + y < costs.get(j + k, budget + 1):
                    costs[j + k] = x + y
        best = budget + 1
        fronts[i] = {}
        for p, cost in sorted(costs.items()):
            if cost < best:
                fronts[i][p] = cost
                best = cost
    return min(fronts[1], default=cap + 1)


def certificate(nodes, prices):
    """Validate a lower bound using only integer arithmetic after parsing.

    For any feasible partition and nonnegative prices, adding the priced
    excess over budget cannot increase its cost. Dynamic programming finds
    the smallest resulting sum over every tree pruning, including ones
    above budget. A second pass with zero costs can exclude all prunings.
    All area constraints refer to the provided binary64 aggregates.
    """
    rows = _parse(nodes)
    if len(prices) != 6:
        raise ValueError("Expected six prices")
    prices = [_integer(p) for p in prices]
    n, area = int(rows[1]["n"]), float(rows[1]["area"])
    budgets = [v * TICKS for v in _budgets(n, True)]
    budgets.extend(n * (100 - q) * TICKS // 100 for q in QUANTILES)
    offset = sum(p * b for p, b in zip(prices, budgets))
    scale = TICKS * PRICE
    bound = {}
    masses = {}
    for i in reversed(rows):
        options = []
        masses[i] = []
        for row in _fits(rows[i]):
            if not row.get("valid", True):
                continue
            burdens = [int(v) * TICKS for v in row["bad"]]
            burdens.extend(_ticks(v, area, n) for v in row["area_bad"])
            burden = sum(p * v for p, v in zip(prices, burdens))
            masses[i].append((int(row["parts"]), burden))
            options.append((int(row["parts"]) * scale + burden, burden))
        if 2 * i in bound and 2 * i + 1 in bound:
            options.append(tuple(a + b for a, b in zip(bound[2 * i], bound[2 * i + 1])))
        if options:
            bound[i] = tuple(map(min, zip(*options)))
    if 1 not in bound:
        return {"prices": prices, "lower": None, "infeasible": True}
    num = bound[1][0] - offset
    lower = max(1, -(-num // scale))
    if any(prices) and lower < 2048 and bound[1][1] <= offset:
        lower = _frontier(rows, masses, offset, min(2048, lower + 16))
    return {
        "prices": prices,
        "lower": lower,
        "infeasible": bound[1][1] > offset,
        "numerator": str(num),
        "denominator": str(scale),
    }


def _selection(rows, scores, variants=None):
    choice = {}
    if variants is None:
        variants = {i: 0 for i in rows}
    pending = [1]
    selected = []
    splits = []
    while pending:
        i = pending.pop()
        if scores[i]:
            choice[i] = list(_fits(rows[i]))[variants[i]]
            if not choice[i].get("valid", True):
                return None
            selected.append(i)
        elif 2 * i in rows:
            splits.append(i)
            pending.extend((2 * i, 2 * i + 1))
        else:
            return None
    n, a = int(rows[1]["n"]), float(rows[1]["area"])
    mass = [math.fsum(choice[i]["area_bad"][j] for i in selected) for j in range(3)]
    bad = [sum(int(choice[i]["bad"][j]) for i in selected) for j in range(3)]
    if any(v > b for v, b in zip(bad, _budgets(n, False))) or any(
        v * 100 > a * (100 - q) for v, q in zip(mass, QUANTILES)
    ):
        return None
    return {
        "selected": sorted(selected),
        "variants": {str(i): int(variants[i]) for i in sorted(selected)},
        "splits": sorted(splits),
        "parts": sum(int(choice[i]["parts"]) for i in selected),
        "seams": sum(int(choice[i]["seams"]) for i in selected)
        + sum(int(rows[i]["split"]) for i in splits),
        "length": math.fsum(choice[i]["length"] for i in selected)
        + math.fsum(rows[i]["split_length"] for i in splits),
        "bad": bad,
        "area_bad": mass,
    }


def solve(nodes, seconds=30, secondary="edges"):
    """First minimize connected patches. Use edge count or length to break ties."""
    if not 0 < seconds < math.inf or secondary not in ("edges", "length"):
        raise ValueError("Invalid budget or secondary objective")
    rows = _parse(nodes)
    proof = certificate(nodes, [0] * 6)
    report = {
        "selected": [],
        "variants": {},
        "secondary": secondary,
        "parts": None,
        "seams": None,
        "length": None,
        "lower": proof["lower"],
        "proof": proof,
        "optimal": False,
        "status": "no_valid_cover",
    }
    if proof["infeasible"]:
        return report
    ids = list(rows)
    m = len(ids)
    n, a = int(rows[1]["n"]), float(rows[1]["area"])
    pos = {i: k for k, i in enumerate(ids)}
    # First m variables activate the shared geometric split for each node.
    # Each subsequent variable selects one fit at one node.
    count = m + sum(1 + len(row.get("alternatives", ())) for row in rows.values())
    upper = np.zeros(count)
    cost = np.zeros(count)
    tie = np.zeros(count)
    usage = np.zeros((6, count))
    key, split_key = (
        ("seams", "split") if secondary == "edges" else ("length", "split_length")
    )
    rr, cc, values = [], [], []
    slices = {}
    z = m
    for k, i in enumerate(ids):
        row = rows[i]
        start = z
        for fit in _fits(row):
            if fit.get("valid", True):
                upper[z] = 1
                cost[z] = fit["parts"]
                tie[z] = fit[key]
                usage[:3, z] = fit["bad"]
                usage[3:, z] = np.asarray(fit["area_bad"]) * (n / a)
            rr.append(k)
            cc.append(z)
            values.append(1)
            z += 1
        slices[i] = slice(start, z)
        if 2 * i in rows:
            upper[k] = 1
            tie[k] = row[split_key]
        # Select one fit or split this region iff its parent was split.
        rr.append(k)
        cc.append(k)
        values.append(1)
        if i != 1:
            rr.append(k)
            cc.append(pos[i // 2])
            values.append(-1)
    links = coo_matrix((values, (rr, cc)), shape=(m, count)).tocsr()
    rhs = np.zeros(m)
    rhs[0] = 1
    cap = [n * (100 - q) / 100 for q in QUANTILES]
    optimistic = np.asarray(_budgets(n, True) + cap)
    strict = np.asarray(_budgets(n, False) + cap)
    # Nonnegative slack permits a finite dual even for infeasible quotas.
    lp = linprog(
        np.r_[cost, 1e5],
        A_ub=np.c_[usage, -np.ones(6)],
        b_ub=optimistic,
        A_eq=hstack([links, csr_matrix((m, 1))]),
        b_eq=rhs,
        bounds=np.column_stack((np.zeros(count + 1), np.r_[upper, np.inf])),
        method="highs",
        options={"time_limit": seconds},
    )
    candidates = []
    if lp.success:
        proof = certificate(
            nodes, [max(0, round(-PRICE * v)) for v in lp.ineqlin.marginals]
        )
        report.update(proof=proof, lower=proof["lower"])
        if proof["infeasible"]:
            report.update(status="catalog_infeasible")
            return report
        # One common threshold turns fractional tree flow into a pruning.
        variants = {i: int(lp.x[slices[i]].argmax()) for i in ids}
        for t in (0.5, 0.25, 0.75, 1e-7, 1 - 1e-7):
            choice = _selection(
                rows, {i: lp.x[k] < t for k, i in enumerate(ids)}, variants
            )
            if choice:
                candidates.append(choice)
    # The total secondary term is <1, so one fewer patch always wins.
    target = cost + 0.5 * tie / max(1.0, tie.sum())
    mip = milp(
        target,
        integrality=np.ones(count),
        bounds=Bounds(0, upper),
        constraints=[
            LinearConstraint(links, rhs, rhs),
            LinearConstraint(csr_matrix(usage), -np.inf, strict),
        ],
        options={"time_limit": seconds, "mip_rel_gap": 0.0},
    )
    report.update(solver_status=int(mip.status), status="unresolved")
    if mip.x is not None:
        variants = {i: int(mip.x[slices[i]].argmax()) for i in ids}
        choice = _selection(
            rows, {i: mip.x[k] < 0.5 for k, i in enumerate(ids)}, variants
        )
        if choice:
            candidates.append(choice)
    if candidates:
        best = min(candidates, key=lambda r: (r["parts"], r[key]))
        if best["parts"] < report["lower"]:
            raise ArithmeticError("Candidate below verified lower bound")
        report.update(best, status="feasible", optimal=best["parts"] == report["lower"])
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("nodes", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--secondary", choices=("edges", "length"), default="edges")
    args = p.parse_args()
    raw = args.nodes.read_bytes()
    result = solve(json.loads(raw), args.seconds, args.secondary)
    result["catalog_sha256"] = hashlib.sha256(raw).hexdigest()
    with args.report.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    if not result["selected"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
