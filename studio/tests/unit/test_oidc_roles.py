"""Only exact membership in a validated OIDC group claim grants administration."""

from types import SimpleNamespace

import jwt
import pytest
from studio_api import auth
from studio_api.settings import Settings


@pytest.mark.parametrize(
    ("claims", "expected"),
    [
        ({"groups": ["viewer", "studio-admin"]}, True),
        ({"roles": ["studio-admin"]}, True),
        ({"groups": "studio-admin"}, True),
        ({"groups": "studio-admin-assistant"}, False),
        ({"roles": ["studio-admin-assistant"]}, False),
        ({"groups": {"studio-admin": False}}, False),
        ({"groups": [None, "studio-admin"]}, False),
        ({"groups": 1}, False),
        ({}, False),
    ],
)
def test_oidc_admin_group_membership(monkeypatch, claims, expected):
    config = Settings(oidc_issuer="https://issuer.test", oidc_audience="studio", oidc_admin_group="studio-admin")
    jwks = SimpleNamespace(get_signing_key_from_jwt=lambda token: SimpleNamespace(key="fixture"))
    monkeypatch.setattr(auth, "_jwks", lambda issuer: jwks)
    monkeypatch.setattr(jwt, "decode", lambda *args, **kwargs: {"sub": "user", **claims})
    assert auth._verify_oidc("token", config).is_admin is expected
