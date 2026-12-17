import io
import json
import os
import unittest
import urllib.error
from unittest.mock import patch

from tools.qualification import private_pilot as pilot


class PrivatePilot(unittest.TestCase):
    def test_rejects_insecure_origin_before_request(self):
        with (
            patch.dict(os.environ, STUDIO_SMOKE_BEARER_TOKEN="owner"),
            patch("urllib.request.OpenerDirector.open", side_effect=AssertionError),
            self.assertRaises(RuntimeError),
        ):
            pilot.check_origin("http://localhost", "a" * 64, "project", "other", {})

    def test_cross_project_access_blocks_pilot(self):
        with (
            patch.dict(os.environ, STUDIO_SMOKE_BEARER_TOKEN="owner"),
            patch(
                "urllib.request.OpenerDirector.open",
                side_effect=[
                    io_response({}),
                    io_response({"runs": []}),
                    io_response({"runs": []}),
                ],
            ),
            self.assertRaisesRegex(ValueError, "cross-project"),
        ):
            pilot.check_origin(
                "https://studio.example", "a" * 64, "project", "other", {}
            )

    def test_wrong_runtime_blocks_pilot(self):
        with (
            patch.dict(os.environ, STUDIO_SMOKE_BEARER_TOKEN="owner"),
            patch(
                "urllib.request.OpenerDirector.open",
                side_effect=[
                    io_response({}),
                    io_response({"runs": []}),
                    urllib.error.HTTPError("", 403, "", {}, None),
                    urllib.error.HTTPError("", 401, "", {}, None),
                    io_response({"status": "ready", "checks": {"worker": "ONLINE"}}),
                    io_response({"runtime_identity": {}}),
                ],
            ),
            self.assertRaisesRegex(ValueError, "runtime mismatch"),
        ):
            pilot.check_origin(
                "https://studio.example", "a" * 64, "project", "other", {}
            )


def io_response(data):
    response = io.BytesIO(json.dumps(data).encode())
    response.status = 200
    return response
