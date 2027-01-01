"""Studio configuration with production safety checks."""

from __future__ import annotations

from functools import lru_cache
from ipaddress import IPv4Network, IPv6Network, ip_network
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="STUDIO_", env_file=".env", extra="ignore")

    env: Literal["dev", "test", "local-check", "production"] = "dev"
    bind_host: str = "127.0.0.1"
    web_root: Path | None = None
    mcp_allowed_hosts: str = "localhost:*,127.0.0.1:*,[::1]:*"
    mcp_allowed_origins: str = ""
    database_url: str = "sqlite:///./studio-data/studio.db"
    data_root: Path = Path("./studio-data")
    native_only: bool = True
    engine_sha256: str | None = None

    engine_cuda_sha256: str | None = None
    engine_surface_cuda_sha256: str | None = None
    engine_cudss_sha256: str | None = None
    engine_provider_sha256: str | None = None
    engine_inference_cuda: bool = False
    engine_online_fetch: bool = False

    @field_validator(
        "engine_sha256",
        "engine_cuda_sha256",
        "engine_surface_cuda_sha256",
        "engine_cudss_sha256",
        "engine_provider_sha256",
        mode="before",
    )
    @classmethod
    def _engine_digest(cls, value):
        import re

        if isinstance(value, str) and not value.strip():
            return None
        if value is not None and not re.fullmatch("[a-f0-9]{64}", value):
            raise ValueError("Expected a lowercase SHA-256 digest for the engine, provider or CUDA plugin")
        return value

    managed_roots: str = ""
    import_roots: str = ""
    import_authorization_root: Path | None = None
    preview_url: str = "http://127.0.0.1:8010"
    preview_token: str = "dev-preview-token"
    auth_mode: str = "dev"
    dev_user: str = "dev"
    dev_admin: bool = True
    oidc_issuer: str | None = None
    oidc_audience: str | None = None
    oidc_jwks_url: str | None = None
    oidc_admin_group: str | None = None
    cors_origins: str = "http://127.0.0.1:5173,http://localhost:5173"
    worker_token: str = "dev-worker-token"
    require_https: bool = False
    trusted_proxy_ips: str = "127.0.0.1,::1"
    run_heartbeat_seconds: float = 5.0
    run_stale_seconds: float = 60.0
    stop_grace_seconds: float = 120.0
    kill_after_seconds: float = 30.0
    plan_ttl_seconds: int = 900
    retention_grace_days: int = 30
    max_upload_bytes: int = 8 << 30
    max_import_bytes: int = 64 << 30
    allow_remote_imports: bool = False
    remote_import_allowlist: str = ""
    log_level: str = "INFO"

    @field_validator("import_authorization_root", mode="before")
    @classmethod
    def _unset_when_blank(cls, value):
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("trusted_proxy_ips", mode="after")
    @classmethod
    def _validate_trusted_proxy_ips(cls, value: str) -> str:
        _parse_trusted_proxy_networks(value)
        return value

    @field_validator("data_root", mode="after")
    @classmethod
    def _absolute_data_root(cls, value: Path) -> Path:
        return value.expanduser().resolve()

    @model_validator(mode="after")
    def _production_checks(self) -> "Settings":
        if self.env == "production":
            if not self.native_only:
                raise ValueError("production requires the native worker")
            if self.auth_mode != "oidc":
                raise ValueError("production requires STUDIO_AUTH_MODE=oidc")
            if not (self.oidc_issuer and self.oidc_audience):
                raise ValueError("production requires OIDC issuer and audience")
            for endpoint in (self.oidc_issuer, self.oidc_jwks_url):
                if endpoint:
                    url = urlsplit(endpoint)
                    if (
                        not url.hostname
                        or url.username is not None
                        or url.fragment
                        or (
                            url.scheme != "https"
                            and not (
                                url.scheme == "http"
                                and url.hostname in ("127.0.0.1", "::1")
                                and endpoint != self.oidc_issuer
                            )
                        )
                    ):
                        raise ValueError("production requires secure OIDC endpoints")
            if not self.require_https:
                raise ValueError("production requires STUDIO_REQUIRE_HTTPS=1")
            for name in ("worker_token", "preview_token"):
                value = getattr(self, name)
                if len(value) < 24 or value.startswith("dev-"):
                    raise ValueError(f"production requires a strong STUDIO_{name.upper()}")
            if self.worker_token == self.preview_token:
                raise ValueError("production requires distinct STUDIO_WORKER_TOKEN and STUDIO_PREVIEW_TOKEN")
        return self

    @property
    def managed_root_paths(self) -> list[Path]:
        if self.managed_roots:
            values = [item.strip() for item in self.managed_roots.split(",") if item.strip()]
        else:
            values = [
                "managed-data",
                "workspaces",
                "published",
                "cache",
                "scratch",
                "runtime-registry",
            ]
        return [self.data_root / value for value in values]

    @property
    def import_root_paths(self) -> list[Path]:
        if self.import_roots:
            return [Path(item.strip()).expanduser().resolve() for item in self.import_roots.split(",") if item.strip()]
        return [self.data_root / "managed-data", self.data_root / "incoming"]

    @property
    def mcp_allowed_host_list(self) -> list[str]:
        return [item.strip() for item in self.mcp_allowed_hosts.split(",") if item.strip()]

    @property
    def mcp_allowed_origin_list(self) -> list[str]:
        return [item.strip() for item in self.mcp_allowed_origins.split(",") if item.strip()]

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    @property
    def remote_allowlist(self) -> list[str]:
        return [item.strip().lower() for item in self.remote_import_allowlist.split(",") if item.strip()]

    @property
    def trusted_proxy_networks(self) -> tuple[IPv4Network | IPv6Network, ...]:
        return _parse_trusted_proxy_networks(self.trusted_proxy_ips)

    def ensure_directories(self) -> None:
        self.data_root.mkdir(parents=True, exist_ok=True)
        for path in self.managed_root_paths:
            path.mkdir(parents=True, exist_ok=True)
        for path in self.import_root_paths:
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=16)
def _parse_trusted_proxy_networks(value: str) -> tuple[IPv4Network | IPv6Network, ...]:
    networks: list[IPv4Network | IPv6Network] = []
    for item in value.split(","):
        entry = item.strip()
        if not entry:
            continue
        try:
            networks.append(ip_network(entry, strict=False))
        except ValueError as error:
            raise ValueError(f"Invalid STUDIO_TRUSTED_PROXY_IPS entry: {entry!r}") from error
    return tuple(networks)


@lru_cache(maxsize=1)
def settings() -> Settings:
    return Settings()
