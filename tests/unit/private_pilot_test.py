import io
import json
import os
import unittest
import urllib.error
from unittest.mock import patch

from tools.qualification import private_pilot as pilot


class PrivatePilot(unittest.TestCase):
    def test_default_output_rejects_checkout(self):
        with (
            patch("tempfile.gettempdir", return_value=str(pilot.ROOT / "build")),
            patch("tempfile.mkdtemp", side_effect=AssertionError),
            patch("os.umask"),
            self.assertRaisesRegex(ValueError, "outside"),
        ):
            pilot.main("", "build")

    def test_live_backup_and_executable_binding(self):
        names = ("api", "worker", "scheduler", "preview", "db")
        snapshot = {
            "containers": {name: name for name in names},
            "images": {name: "image" for name in names},
            "data_root": "/data",
        }
        containers = [
            {
                "Id": name,
                "Image": "image",
                "Config": {
                    "Labels": {"com.docker.compose.service": name},
                    "Hostname": name,
                    "Env": ["STUDIO_ENV=production"],
                },
                "HostConfig": {"ReadonlyRootfs": True, "NetworkMode": "none"},
                "State": {"Running": True},
                "Mounts": [{"Type": "bind", "Source": "/data", "Destination": "/data"}],
            }
            for name in names
        ]

        def check(binary="pin"):
            outputs = [
                " ".join(names),
                json.dumps(containers),
                f"{binary}  /proc/1/exe\npin  /usr/local/bin/sprezzatura\n",
            ]
            with patch("subprocess.check_output", side_effect=outputs):
                return pilot.live_instance(snapshot, {}, "pin")

        self.assertEqual(len(check()), 64)
        with self.assertRaisesRegex(ValueError, "executable"):
            check("changed")
        containers[-1]["Id"] = "new-db"
        with self.assertRaisesRegex(ValueError, "replaced"):
            check()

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
