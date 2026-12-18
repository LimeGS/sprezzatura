"""Check the private Studio pilot without Docker, services or external requests."""

import hashlib
import io
import json
import os
import subprocess
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from studio.tools import private_pilot as pilot


class PrivatePilot(unittest.TestCase):
    def test_standalone_driver(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                ["bash", Path(__file__).with_name("private_pilot.sh"), tmp],
                check=True,
                env={"PATH": os.defpath},
            )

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
        containers[1]["HostConfig"]["NetworkMode"] = "bridge"
        with self.assertRaisesRegex(ValueError, "isolation"):
            check()
        containers[1]["HostConfig"]["NetworkMode"] = "none"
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
            pilot.check_origin("https://studio.example", "a" * 64, "project", "other", {})

    def test_checks_same_deployment_across_rest_and_mcp(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            engine = "a" * 64
            instance = "b" * 64
            candidate = {
                "runtime_identity": {"binary_sha256": engine, "cuda_sha256": None},
                "operations": [
                    {"invocation": op}
                    for op in json.loads((pilot.ROOT / "apps/native/catalogue.json").read_bytes())["queue"]
                ],
                "contract_digest": "c" * 64,
            }
            (root / "contract.log").write_text(json.dumps(candidate))
            (root / "manifest.json").write_bytes(b"{}")
            env = {
                "STUDIO_SMOKE_BEARER_TOKEN": "owner",
                "PILOT_OTHER_TOKEN": "other",
                "PILOT_PROJECT": "project",
                "PILOT_ORIGIN": "https://studio.example",
                "PILOT_MANIFEST_SHA256": hashlib.sha256(b"{}").hexdigest(),
            }
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(pilot, "live_instance", side_effect=[instance, "changed"]) as live,
                patch.object(pilot.smoke, "check_mcp") as mcp,
                patch(
                    "urllib.request.OpenerDirector.open",
                    side_effect=[
                        io_response({}),
                        io_response({"runs": []}),
                        urllib.error.HTTPError("", 404, "", {}, None),
                        urllib.error.HTTPError("", 401, "", {}, None),
                        io_response({"status": "ready", "checks": {"worker": "ONLINE"}}),
                        io_response(candidate | {"instance_sha256": instance}),
                    ],
                ),
                self.assertRaisesRegex(ValueError, "deployment changed"),
            ):
                pilot.check_deployment(root / "manifest.json", root / "contract.log", engine)
            mcp.assert_called_once_with(env["PILOT_ORIGIN"], None, candidate["contract_digest"])
            for call in live.call_args_list:
                self.assertNotIn("STUDIO_SMOKE_BEARER_TOKEN", call.args[1])
                self.assertNotIn("PILOT_OTHER_TOKEN", call.args[1])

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
            pilot.check_origin("https://studio.example", "a" * 64, "project", "other", {})


def io_response(data):
    response = io.BytesIO(json.dumps(data).encode())
    response.status = 200
    return response
