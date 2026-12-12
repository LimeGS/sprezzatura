"""Scalar conversions shared by the FP64 native operator interfaces."""

import math
import operator


def number(value: float) -> float:
    dtype = getattr(value, "dtype", None)
    kind = getattr(dtype, "kind", "")
    if isinstance(value, (bool, str, bytes)) or kind in ("b", "c"):
        raise TypeError("expected a real scalar")
    f = float(value)
    if isinstance(value, int) or kind in ("i", "u"):
        if not math.isfinite(f) or int(f) != operator.index(value):
            raise ValueError("integer cannot be represented exactly as FP64")
    elif kind == "f" and dtype.itemsize > 8 and value != f:
        raise ValueError("floating point value loses precision in FP64")
    return f
