"""Shared coverage constants and pure-Python box algebra across API and science packages."""

from __future__ import annotations

PUBLIC_ROOT = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
MAX_REGIONS = 128


def coverage_error(error, parameter):
    message = (
        str(error)
        if isinstance(error, ValueError)
        else "Cannot resolve input coverage; check acquisition metadata and CT availability."
    )
    return {"code": "COVERAGE_UNKNOWN", "message": message, "field_path": parameter}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def intersection(a, b):
    box = [n for i in range(3) for n in (max(a[2 * i], b[2 * i]), min(a[2 * i + 1], b[2 * i + 1]))]
    return box if all(box[i] < box[i + 1] for i in (0, 2, 4)) else None


def merge_regions(regions: list) -> list:
    regions = sorted({tuple(box) for box in regions})
    previous = None
    while previous != regions:
        previous = regions[:]
        for axis in (0, 2, 4):
            merged = []
            for box in sorted(regions, key=lambda b: (b[:axis] + b[axis + 2 :], b[axis])):
                if (
                    merged
                    and merged[-1][:axis] + merged[-1][axis + 2 :] == box[:axis] + box[axis + 2 :]
                    and box[axis] <= merged[-1][axis + 1]
                ):
                    last = list(merged.pop())
                    last[axis + 1] = max(last[axis + 1], box[axis + 1])
                    merged.append(tuple(last))
                else:
                    merged.append(box)
            regions = sorted(merged)
    return [list(box) for box in regions]
