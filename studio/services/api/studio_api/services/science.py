"""Client of the science service, the only place Studio's scientific code runs.

The service runs inside the pinned CLI image (``studio_preview`` +
``studio_science``).  The API never imports that code, never decodes scientific
data and never starts the CLI runtime; it sends paths and metadata here.

Error mapping keeps call-site semantics:

- structured refusals come back as ``ApiError(status, code, message)``;
- a scientific ``ValueError`` comes back as ``ValueError``;
- other input failures (I/O, archive, database) come back as ``ScienceInputError``
  (an ``OSError``);
- an unreachable service is ``ApiError(503, "SCIENCE_SERVICE_UNAVAILABLE")``.
"""

from __future__ import annotations

import threading
from typing import Any

import httpx

from ..errors import ApiError
from ..settings import settings

TIMEOUT = httpx.Timeout(10.0, read=180.0)
_LOCAL = threading.local()
_override: httpx.Client | None = None


class ScienceInputError(OSError):
    """An input the science function could not read (I/O, archive, database)."""


def use_client(client: httpx.Client | None) -> None:
    """Route calls through ``client`` (tests use the in-process service app)."""
    global _override
    _override = client


def _client() -> httpx.Client:
    if _override is not None:
        return _override
    client = getattr(_LOCAL, "client", None)
    config = settings()
    if client is None or getattr(_LOCAL, "base", None) != config.preview_url:
        client = httpx.Client(base_url=config.preview_url.rstrip("/"), timeout=TIMEOUT, trust_env=False)
        _LOCAL.client, _LOCAL.base = client, config.preview_url
    return client


def _post(name: str, args: dict) -> httpx.Response:
    try:
        response = _client().post(
            f"/science/{name}", json={"args": args}, headers={"X-Preview-Token": settings().preview_token}
        )
    except httpx.HTTPError as error:
        raise ApiError(
            503,
            "SCIENCE_SERVICE_UNAVAILABLE",
            f"The science service (CLI image) is unreachable: {type(error).__name__}",
        ) from error
    if response.status_code == 200:
        return response
    try:
        body = response.json()
    except ValueError:
        body = {}
    if not isinstance(body, dict) or "kind" not in body:
        raise ApiError(
            503,
            "SCIENCE_SERVICE_UNAVAILABLE",
            f"The science service refused {name} ({response.status_code}): {body.get('detail', '')}"[:300],
        )
    kind, message = body.get("kind"), body.get("message") or ""
    if kind == "api":
        raise ApiError(response.status_code, body.get("code") or "SCIENCE_REFUSED", message)
    if kind == "value":
        raise ValueError(message)
    raise ScienceInputError(message)


def call(name: str, **args: Any) -> Any:
    return _post(name, args).json()["result"]


def call_bytes(name: str, **args: Any) -> tuple[bytes, str]:
    response = _post(name, args)
    return response.content, response.headers.get("content-type", "application/octet-stream").split(";")[0]
