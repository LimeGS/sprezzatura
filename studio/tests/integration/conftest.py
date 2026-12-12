"""Fixtures shared by the integration tests."""

import json
from pathlib import Path

import pytest
from studio_api.db import SessionLocal
from studio_api.models import Attempt, Run
from studio_api.settings import settings
from test_coverage import afv, lasagna, registered
from test_run_lifecycle import claim, make_run


@pytest.fixture
def ct(client, headers, project_id):
    path = settings().import_root_paths[-1] / "ct.zarr"
    path.mkdir()
    (path / ".zarray").write_text(
        json.dumps(
            {
                "zarr_format": 2,
                "shape": [100, 120, 140],
                "chunks": [10, 10, 10],
                "dtype": "|u1",
                "compressor": None,
                "fill_value": 0,
                "order": "C",
                "filters": None,
            }
        )
    )
    (path / ".zattrs").write_text(
        json.dumps(
            {
                "multiscales": [
                    {
                        "axes": [{"name": a, "unit": "micrometer"} for a in "zyx"],
                        "datasets": [
                            {"path": "", "coordinateTransformations": [{"type": "scale", "scale": [9, 9, 9]}]}
                        ],
                    }
                ]
            }
        )
    )
    return path, registered(client, headers, project_id, path, "ct")


@pytest.fixture
def donor(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    assignment = claim(client, worker)
    output = Path(assignment["output_path"]).parent / "retry-2"
    output.mkdir()
    (output / "RUN.json").write_text(
        json.dumps(
            {
                "schema": "winding-field-run-v1",
                "status": "FAILED",
                "implementation_sha256": "old-code",
                "config": {"fibres": "/input.afv", "lasagna_input": "/input.json"},
                "stages": {
                    name: {"receipt": receipt, "sha256": "a" * 64}
                    for name, receipt in (("prepare", "PREPARED.json"), ("fibres", "FIBRES.json"))
                },
            }
        )
    )
    with SessionLocal() as db:
        saved = db.get(Run, run["id"])
        saved.operation_id = "wf.run"
        saved.state = "FAILED"
        attempt = db.get(Attempt, assignment["attempt_id"])
        attempt.state = "EXITED"
        attempt.compiled = {**attempt.compiled, "output_path": str(output)}
        db.commit()
    return run["id"], assignment["attempt_id"], output


@pytest.fixture
def request_body(client, headers, project_id, ct):
    path, revision = ct
    return {
        "recipe_id": "ct.run.afv-lasagna.qual-v2.native",
        "parameters": {"device": "cpu", "until": "field"},
        "input_revisions": {
            "source": revision,
            "fibres": afv(client, headers, project_id, path, [[0, 100, 0, 120, 0, 140]]),
            "lasagna_input": lasagna(client, headers, project_id, path, [[0, 0, 0, 140, 120, 100]]),
        },
    }
