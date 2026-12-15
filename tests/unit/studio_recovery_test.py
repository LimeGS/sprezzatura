"""No deployment or Postgres dependencies in the standalone contract checks."""

import copy
import unittest

from tools.studio.studio_recovery import check_refusal


class RefusalTest(unittest.TestCase):
    def setUp(self):
        self.receipt = {
            "state": "EXITED_NO_RECEIPT",
            "attempt_count": 1,
            "operation_id": "wf.demo",
            "publication_state": "NONE",
            "physical_review": "UNVALIDATED",
            "latest_attempt": {
                "worker_id": "worker",
                "state": "EXITED",
                "exit_code": None,
                "process_identity": {},
                "observation": {"receipts": {}},
            },
        }

    def test_refused_launch(self):
        check_refusal(self.receipt, [])

    def test_wrong_state_or_publication(self):
        for key, value in (
            ("state", "COMPLETED"),
            ("publication_state", "PUBLISHED"),
            ("operation_id", "wf.run"),
            ("physical_review", "VALIDATED"),
            ("attempt_count", 2),
        ):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                check_refusal(self.receipt | {key: value}, [])
        with self.assertRaises(RuntimeError):
            check_refusal(self.receipt, [{"verified": False}])

    def test_launched_or_unclaimed(self):
        for key, value in (
            ("state", "QUEUED"),
            ("worker_id", None),
            ("process_identity", {"pid": 10}),
            ("exit_code", 0),
            ("observation", {"receipts": {"field": {}}}),
        ):
            run = copy.deepcopy(self.receipt)
            run["latest_attempt"][key] = value
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                check_refusal(run, [])


class RestoreTest(unittest.TestCase):
    def test_digest_covers_changes_and_boundaries(self):
        from tools.studio.studio_recovery import row_digest

        expected = row_digest([("ab",), ("c",)])
        self.assertEqual(expected[0], 2)
        self.assertNotEqual(expected, row_digest([("a",), ("bc",)]))
        self.assertNotEqual(expected, row_digest([("ab",), ("d",)]))

    def test_corrupt_or_incomplete_payload(self):
        import tempfile
        from pathlib import Path

        from tools.studio.studio_recovery import index_payload

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry = root / "FIELD.json"
            entry.write_bytes(b"{}")
            original = index_payload(root)
            self.assertEqual(len(original), 1)
            entry.write_bytes(b"[]")
            self.assertNotEqual(original, index_payload(root))
            entry.unlink()
            self.assertNotEqual(original, index_payload(root))
            entry.symlink_to("nonexistent")
            with self.assertRaisesRegex(RuntimeError, "link"):
                index_payload(root)

    def test_archive_rejects_foreign_or_aliased_members_before_restore(self):
        import tarfile
        import tempfile
        from pathlib import Path

        from tools.studio.studio_recovery import unpack

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "backup.tar.gz"
            for names in (
                ("pgdata/test",),
                ("payload/../pgdata/test",),
                ("payload/test", "payload/test"),
                ("payload/./test",),
            ):
                with self.subTest(names=names):
                    with tarfile.open(archive, "w:gz") as bundle:
                        for name in names:
                            bundle.addfile(tarfile.TarInfo(name))
                    with self.assertRaisesRegex(RuntimeError, "archive member"):
                        unpack(root, archive)
            self.assertEqual(list(root.iterdir()), [archive])


class RestoredProductsTest(unittest.TestCase):
    def test_artifacts_cannot_alias_or_change_after_restart(self):
        from pathlib import Path
        from unittest.mock import Mock, patch

        from tools.studio.studio_recovery import restored_artifacts

        field = {
            "run_id": "job",
            "id": "1",
            "kind": "field_receipt",
            "verified": True,
            "relative_path": "field.json",
            "bytes": 6,
            "sha256": "a" * 64,
        }
        mesh = dict(
            field,
            id="2",
            kind="unknown_receipt",
            relative_path="meshes/RUN.json",
            sha256="b" * 64,
        )
        files = {
            "workspaces/job/cli-output/" + a["relative_path"]: (a["bytes"], a["sha256"])
            for a in (field, mesh)
        }
        for name in ("MESH.json", "mesh.sqlite"):
            files["workspaces/job/cli-output/meshes/" + name] = (8, "d" * 64)
        client = Mock()
        response = client.get.return_value.raise_for_status.return_value

        def replay(items):
            response.json.return_value = {"artifacts": items}
            with (
                patch(
                    "tools.studio.studio_recovery.verify_receipts",
                    return_value=(field["sha256"], "c" * 64),
                ),
                patch(
                    "tools.studio.studio_recovery.mesh_binding", return_value={}
                ) as probe,
            ):
                result = restored_artifacts(
                    client, "/project/runs/job", Path("/fixture"), files, 2, Path("cli")
                )
                probe.assert_called_once_with(
                    Path("cli"),
                    Path("/fixture/workspaces/job/cli-output/meshes"),
                    {
                        "RUN.json": "b" * 64,
                        "MESH.json": "d" * 64,
                        "mesh.sqlite": "d" * 64,
                    },
                )
                return result

        baseline = replay([field, mesh])
        self.assertEqual(replay([mesh, field]), baseline)
        for changed in (
            dict(mesh, id="3"),
            dict(mesh, kind="chart"),
            dict(mesh, verified=False),
        ):
            with self.subTest(changed=changed):
                result = replay([field, changed])
                self.assertNotEqual(
                    result["artifact_index_sha256"], baseline["artifact_index_sha256"]
                )
        self.assertEqual(result["api_unverified_kinds"], ["unknown_receipt"])
        self.assertEqual(result["api_verified_count"], 1)
        for forged in (
            [field, dict(field, id="2", kind="mesh")],
            [field, dict(mesh, verified=False, kind="mesh")],
            [field, dict(mesh, relative_path="./meshes/RUN.json")],
            [
                field,
                dict(
                    mesh,
                    relative_path="/fixture/workspaces/job/cli-output/meshes/RUN.json",
                ),
            ],
            [dict(field, verified="false"), mesh],
            [field, dict(mesh, bytes=5)],
            [field, dict(mesh, id="1")],
        ):
            with self.subTest(forged=forged), self.assertRaises(RuntimeError):
                replay(forged)

    def test_binding_requires_all_three_matching_digests_and_reader_success(self):
        import json
        import subprocess
        from pathlib import Path
        from unittest.mock import patch

        from tools.studio.studio_recovery import mesh_binding

        hashes = {"RUN.json": "a" * 64, "MESH.json": "b" * 64, "mesh.sqlite": "c" * 64}
        cli, root = Path("/cli"), Path("/fixture/meshes")
        with patch("tools.studio.studio_recovery.subprocess.run") as run:
            run.return_value.stdout = json.dumps(hashes)
            self.assertEqual(mesh_binding(cli, root, hashes), hashes)
            self.assertTrue(run.call_args.kwargs["check"])
            for name in hashes:
                with self.subTest(name=name), self.assertRaises(RuntimeError):
                    run.return_value.stdout = json.dumps(hashes | {name: "e" * 64})
                    mesh_binding(cli, root, hashes)
            run.side_effect = subprocess.CalledProcessError(1, [cli])
            with self.assertRaises(subprocess.CalledProcessError):
                mesh_binding(cli, root, hashes)
