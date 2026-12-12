"""Single-person folder authorization stays inside its disk and project boundary."""

from pathlib import Path

import pytest
from studio_api.settings import settings
from studio_scheduler.main import process_imports


@pytest.fixture
def disk(tmp_path, monkeypatch):
    root = tmp_path / "datasets"
    root.mkdir()
    monkeypatch.setattr(settings(), "import_authorization_root", root)
    return root


def authorize(client, headers, project_id, path):
    return client.post(f"/v1/projects/{project_id}/import-roots", headers=headers, json={"path": str(path)})


def test_authorized_folder_is_project_scoped_and_idempotent(client, headers, project_id, disk):
    folder = disk / "dataset"
    folder.mkdir()
    source = folder / "receipt.json"
    source.write_text('{"source": "external"}')
    body = {"name": "External", "mode": "register", "source_path": str(source)}
    assert client.post(f"/v1/projects/{project_id}/imports", headers=headers, json=body).status_code == 403
    granted = authorize(client, headers, project_id, folder)
    assert granted.status_code == 201, granted.text
    assert granted.json()["read_only"] is True
    assert authorize(client, headers, project_id, folder).json()["id"] == granted.json()["id"]
    roots = client.get(f"/v1/projects/{project_id}/import-roots", headers=headers).json()
    assert roots["authorization_root"] == str(disk)
    assert len(roots["roots"]) == 1
    response = client.post(f"/v1/projects/{project_id}/imports", headers=headers, json=body)
    assert response.status_code == 202, response.text
    process_imports(settings())
    job = client.get(f"/v1/projects/{project_id}/imports/{response.json()['id']}", headers=headers).json()
    assert job["state"] == "COMPLETED", job
    other = client.post("/v1/projects", headers=headers, json={"name": "Other", "slug": "other"}).json()
    assert client.post(f"/v1/projects/{other['id']}/imports", headers=headers, json=body).status_code == 403
    assert client.get(f"/v1/projects/{other['id']}/import-roots", headers=headers).json()["roots"] == []


@pytest.mark.parametrize("target", ["outside", "mount", "relative", "symlink"])
def test_unsafe_authorization_is_rejected(client, headers, project_id, disk, target):
    outside = disk.parent / "outside"
    outside.mkdir()
    (disk / "link").symlink_to(outside, target_is_directory=True)
    path = {"outside": outside, "mount": disk, "relative": Path("dataset"), "symlink": disk / "link"}[target]
    response = authorize(client, headers, project_id, path)
    assert response.status_code in {403, 422}, response.text


def test_substituted_grant_symlink_is_not_an_import_root(client, headers, project_id, disk):
    folder = disk / "dataset"
    folder.mkdir()
    assert authorize(client, headers, project_id, folder).status_code == 201
    folder.rmdir()
    outside = disk.parent / "outside"
    outside.mkdir()
    (outside / "secret.json").write_text("{}")
    folder.symlink_to(outside, target_is_directory=True)
    response = client.post(
        f"/v1/projects/{project_id}/imports",
        headers=headers,
        json={"name": "No", "mode": "register", "source_path": str(folder / "secret.json")},
    )
    assert response.status_code in {403, 422}, response.text


def test_operator_can_authorize_without_admin_ui_but_viewer_cannot(client, headers, project_id, disk):
    from studio_api.db import SessionLocal
    from studio_api.models import Membership

    with SessionLocal() as session:
        session.add_all(
            [
                Membership(project_id=project_id, subject="operator", role="operator"),
                Membership(project_id=project_id, subject="reader", role="viewer"),
            ]
        )
        session.commit()
    folder = disk / "dataset"
    folder.mkdir()
    assert authorize(client, {"X-Studio-User": "operator"}, project_id, folder).status_code == 201
    assert authorize(client, {"X-Studio-User": "reader"}, project_id, folder).status_code == 403
    assert client.get(f"/v1/projects/{project_id}/import-roots", headers={"X-Studio-User": "reader"}).status_code == 403


def test_duplicate_authorization_race_returns_winning_grant(client, project_id, disk):
    from sqlalchemy import event
    from studio_api.db import SessionLocal
    from studio_api.models import ImportRoot
    from studio_api.services.import_roots import authorize

    folder = disk / "dataset"
    folder.mkdir()
    with SessionLocal() as session:
        inserted = False

        # Insert the competing grant after the first lookup but before this insert.
        def competing_grant(state):
            nonlocal inserted
            result = state.invoke_statement()
            if not inserted:
                inserted = True
                with SessionLocal() as other:
                    winner = ImportRoot(project_id=project_id, path=str(folder), created_by="other")
                    other.add(winner)
                    other.commit()
            return result

        event.listen(session, "do_orm_execute", competing_grant, retval=True)
        root = authorize(session, project_id, str(folder), "dev", "test")
        assert root.created_by == "other"
        session.commit()


def test_folder_authorization_is_off_until_configured(client, headers, project_id, tmp_path):
    folder = tmp_path / "dataset"
    folder.mkdir()
    assert client.get(f"/v1/projects/{project_id}/import-roots", headers=headers).json()["authorization_root"] is None
    response = authorize(client, headers, project_id, folder)
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "IMPORT_FOLDER_DISABLED"
