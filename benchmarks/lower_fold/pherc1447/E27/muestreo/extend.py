"""Extend the geometric sampler without modifying input publications."""

from build_band import build
from edges import audit
from reference import KEYS
from verify import verify

if __name__ == "__main__":
    for tag in (*KEYS, "AB90-repair"):
        build(tag, "full")
        verify(tag, "full")
        audit(tag, "full")
