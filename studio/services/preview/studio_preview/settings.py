"""Preview-pool configuration, independent from the API process."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class PreviewSettings:
    data_root: Path
    preview_token: str
    preview_host: str
    preview_port: int
    log_level: str
    extra_roots: list[Path] = field(default_factory=list)


def managed_roots() -> list[Path]:
    config = preview_settings()
    names = ("managed-data", "workspaces", "published", "cache", "scratch", "runtime-registry", "incoming", "engine")
    return [config.data_root / name for name in names] + config.extra_roots


def preview_settings() -> PreviewSettings:
    data_root = Path(os.environ.get("STUDIO_DATA_ROOT", "./studio-data")).expanduser().resolve()
    extra = [
        Path(item.strip()).expanduser().resolve()
        for item in os.environ.get("STUDIO_PREVIEW_ROOTS", "").split(",")
        if item.strip()
    ]
    return PreviewSettings(
        data_root=data_root,
        preview_token=os.environ.get("STUDIO_PREVIEW_TOKEN", "dev-preview-token"),
        preview_host=os.environ.get("STUDIO_PREVIEW_HOST", "127.0.0.1"),
        preview_port=int(os.environ.get("STUDIO_PREVIEW_PORT", "8010")),
        log_level=os.environ.get("STUDIO_LOG_LEVEL", "INFO"),
        extra_roots=extra,
    )
