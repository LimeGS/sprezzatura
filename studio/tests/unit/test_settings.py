"""Production settings refuse development credentials."""

import pytest
from pydantic import ValidationError
from studio_api.settings import Settings

STRONG = "s" * 32
PRODUCTION = dict(
    native_only=True,
    env="production",
    auth_mode="oidc",
    oidc_issuer="https://issuer.example",
    oidc_audience="studio",
    require_https=True,
    worker_token="w" * 32,
    preview_token=STRONG,
)


@pytest.mark.parametrize(
    "overrides",
    [
        {"env": "prod"},
        {"native_only": False},
        {"oidc_issuer": "http://issuer.example"},
        {"oidc_jwks_url": "http://keys.example"},
        {"oidc_jwks_url": "https://user@keys.example"},
    ],
)
def test_production_rejects_unsafe_configuration(overrides):
    with pytest.raises(ValidationError):
        Settings(**{**PRODUCTION, **overrides})


def test_production_accepts_strong_tokens():
    assert Settings(**PRODUCTION).preview_token == STRONG


def test_production_refuses_the_same_strong_token_for_both_services():
    with pytest.raises(ValidationError, match="distinct STUDIO_WORKER_TOKEN and STUDIO_PREVIEW_TOKEN"):
        Settings(**{**PRODUCTION, "worker_token": STRONG})


@pytest.mark.parametrize("name", ["worker_token", "preview_token"])
@pytest.mark.parametrize("value", ["short", "dev-preview-token-change-me-0123456789"])
def test_production_refuses_weak_or_development_tokens(name, value):
    with pytest.raises(ValidationError, match=name.upper()):
        Settings(**{**PRODUCTION, name: value})


def test_blank_import_authorization_root_means_off():
    assert Settings(import_authorization_root="").import_authorization_root is None
    assert str(Settings(import_authorization_root="/srv/datasets").import_authorization_root) == "/srv/datasets"


def test_trusted_proxy_ips_defaults_and_cidrs():
    default = Settings()
    assert [str(net) for net in default.trusted_proxy_networks] == ["127.0.0.1/32", "::1/128"]
    custom = Settings(trusted_proxy_ips=" 10.0.0.0/8, 172.16.0.5, fd00::/8 ")
    assert [str(net) for net in custom.trusted_proxy_networks] == ["10.0.0.0/8", "172.16.0.5/32", "fd00::/8"]
    assert Settings(trusted_proxy_ips="").trusted_proxy_networks == ()


@pytest.mark.parametrize("value", ["not-an-ip", "127.0.0.1,999.0.0.1", "proxy.internal"])
def test_trusted_proxy_ips_rejects_invalid_entries(value):
    with pytest.raises(ValidationError, match="STUDIO_TRUSTED_PROXY_IPS"):
        Settings(trusted_proxy_ips=value)
