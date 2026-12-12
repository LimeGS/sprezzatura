"""Structured API errors."""

from __future__ import annotations

from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse


class ApiError(Exception):
    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        field_path: str | None = None,
        operation_id: str | None = None,
        reason_details: dict[str, Any] | None = None,
        allowed_actions: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.field_path = field_path
        self.operation_id = operation_id
        self.reason_details = reason_details or {}
        self.allowed_actions = allowed_actions or []


def error_response(request: Request, error: ApiError) -> JSONResponse:
    correlation = getattr(request.state, "correlation_id", None)
    return JSONResponse(
        status_code=error.status_code,
        content={
            "error": {
                "code": error.code,
                "message": error.message,
                "field_path": error.field_path,
                "operation_id": error.operation_id,
                "reason_details": error.reason_details,
                "allowed_actions": error.allowed_actions,
                "correlation_id": correlation,
            }
        },
        headers={"X-Correlation-ID": correlation} if correlation else None,
    )
