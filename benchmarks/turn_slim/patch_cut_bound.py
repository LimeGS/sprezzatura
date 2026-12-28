"""Exclude cheaper chart and seam budgets by the 20% distortion area alone.

Use after checking feasibility of a candidate by the full set of constraints.
This bound covers only enumerated UV fits and allowed recursive partitions.
Inputs are the binary64 physical-area aggregates of the catalog. Comparisons
of their sums to the 1% budget use exact rational arithmetic.
"""

from fractions import Fraction

if __package__:
    from .patch_select import _fits, _integer, _parse
else:
    from patch_select import _fits, _integer, _parse


def edge_bound(nodes, parts, seams):
    """Find the least area above 20% for each strictly cheaper class.

    At a fixed component count, a state with more severed edges and at
    least as much bad area can be replaced everywhere by the cheaper state.
    Smaller subtrees get a tighter limit by reserving the unavoidable
    number of components in the siblings on their path to the root.
    """
    parts, seams = _integer(parts, 1), _integer(seams)
    rows = _parse(nodes)
    area = Fraction(float(rows[1]["area"]))
    fits = {i: [f for f in _fits(r) if f.get("valid", True)] for i, r in rows.items()}
    minimum = {}
    for i in reversed(rows):
        counts = [int(v["parts"]) for v in fits[i]]
        if 2 * i in rows:
            counts.append(minimum[2 * i] + minimum[2 * i + 1])
        minimum[i] = min(counts, default=parts + 1)

    cap = {1: parts}
    for i in rows:
        if i > 1:
            cap[i] = cap[i // 2] - minimum[i ^ 1]
    frontier = {}
    for i in reversed(rows):
        options = {}
        for v in fits[i]:
            if v["parts"] <= cap[i]:
                key = int(v["parts"]), int(v["seams"])
                cost = Fraction(float(v["area_bad"][2]))
                options[key] = min(options.get(key, cost), cost)
        if 2 * i in rows:
            left, right = frontier.pop(2 * i), frontier.pop(2 * i + 1)
            for a, s, x in left:
                for b, t, y in right:
                    if a + b > cap[i]:
                        break
                    key = a + b, s + t + int(rows[i]["split"])
                    cost = x + y
                    options[key] = min(options.get(key, cost), cost)
        frontier[i] = []
        best = {}
        for (c, k), m in sorted(options.items()):
            if c not in best or m < best[c]:
                frontier[i].append((c, k, m))
                best[c] = m

    def exclude(states):
        value = min(states, default=None)
        if value is None:
            return {"excluded": True, "min_bad_percent": None}
        ratio = value * 100 / area
        return {
            "excluded": ratio > 1,
            "min_bad_percent": float(ratio),
            "exact_percent": str(ratio),
        }

    fewer = exclude(m for c, k, m in frontier[1] if c < parts)
    shorter = exclude(m for c, k, m in frontier[1] if c == parts and k < seams)
    return {
        "parts": parts,
        "seams": seams,
        "fewer_parts": fewer,
        "same_parts_fewer_edges": shorter,
        "cheaper_excluded": fewer["excluded"] and shorter["excluded"],
    }
