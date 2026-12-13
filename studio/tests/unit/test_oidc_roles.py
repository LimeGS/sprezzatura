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


def test_first_requests_share_one_user_even_if_another_request_inserts_first(tmp_path):
    from sqlalchemy import create_engine, event, select
    from sqlalchemy.orm import Session
    from studio_api.models import User

    engine = create_engine(f"sqlite:///{tmp_path / 'users.db'}")
    User.__table__.create(engine)
    principal = auth.Principal(subject="first-login", display_name="Updated", auth_mode="oidc")
    with Session(engine) as first:
        # Interleave a committed request immediately before the first INSERT.
        @event.listens_for(first.connection(), "before_cursor_execute")
        def competing_request(conn, cursor, statement, parameters, context, executemany):
            if context.isinsert and context.compiled.statement.table.name == "users":
                with Session(engine) as other:
                    other.add(User(id="winner", subject=principal.subject, email="user@example.org"))
                    other.commit()

        user = auth.upsert_user(first, principal)
        assert user.id == "winner"
        first.commit()
    with Session(engine) as session:
        (saved,) = session.scalars(select(User)).all()
        assert saved.email == "user@example.org"
        assert saved.display_name == "Updated"
        assert not saved.is_admin
