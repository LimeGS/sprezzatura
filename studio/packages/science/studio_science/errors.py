"""Errors that cross the science-service boundary with their API code."""

from __future__ import annotations


class ScienceError(Exception):
    """A structured refusal; the API re-raises it as ``ApiError(status, code, message)``."""

    def __init__(self, code: str, message: str, *, status: int = 422) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
