"""Public streamed-field inspection (metadata and an immutable commit only)."""

from __future__ import annotations


def inspect(url: str) -> dict:
    from studio_adapters.zarr_field import inspect_stream

    return inspect_stream(url)
