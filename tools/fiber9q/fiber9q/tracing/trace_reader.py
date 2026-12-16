"""Check native 9 µm trace totals with the repository's fibre quality reader."""

import math
from pathlib import Path


def verify_traces(path: Path, metrics: dict) -> None:
    """Reject a mismatch between a SPZFIBR1 cube and its f9trace::score report."""
    from benchmarks.fibre_quality.curves import load_spzfibr

    if metrics.get("pitch_um") != 9:
        raise ValueError(f"{path}: expected pitch_um of 9")
    lengths: dict[str, list[float]] = {"v": [], "h": []}
    curves = load_spzfibr(path)
    # The generic reader treats every nonzero family as H. Only 0 and 1
    # are legal in this benchmark, so also check each original byte.
    with path.open("rb") as raw:
        raw.seek(8)
        for curve in curves:
            if raw.read(1) not in (b"\0", b"\1"):
                raise ValueError(f"{path}: invalid family on path {curve.id}")
            raw.seek(4 + 12 * len(curve.xyz), 1)
            length = curve.length() * 9
            if not math.isfinite(length) or length <= 0:
                raise ValueError(f"{path}: invalid length on path {curve.id}")
            lengths[curve.family.lower()].append(length)

    lengths["all"] = lengths["v"] + lengths["h"]
    for family, values in lengths.items():
        row = metrics[family]
        count = row["predicted_paths"]
        if type(count) is not int or count != len(values):
            raise ValueError(
                f"{path}: {family}.predicted_paths={count}, found {len(values)}"
            )
        total = math.fsum(values)
        # The native quadrature and NumPy sum segment lengths in different orders.
        length = row["predicted_length_um"]
        if type(length) not in (int, float) or not math.isclose(
            length, total, rel_tol=1e-8, abs_tol=1e-7
        ):
            raise ValueError(
                f"{path}: {family}.predicted_length_um={length}, found {total}"
            )
