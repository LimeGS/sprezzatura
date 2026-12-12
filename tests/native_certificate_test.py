import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from tools import native_certificate as cert


class NativeCertificate(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.header = f"WFAMG1 {cert.digest(cert.ROWS)} 1"

    def decode(self, lines):
        payload = ("\n".join(lines) + "\n").encode()
        pointer = cert.digest(payload)
        (self.root / pointer).write_bytes(payload)
        (self.root / "CURRENT").write_text(pointer)
        return cert.decode(self.root, "WFAMG1")[1]

    def test_amg_requires_complete_even_rehashed_vectors(self):
        valid = [self.header, "2 3 4 5", "0 0 0 0", "0 3 4 5"]
        self.assertEqual(self.decode(valid), (2, 3, 4, 5))
        for i in range(1, 4):
            for line in ("0", "0 0 0 0 0", "0 nan 3 4"):
                with (
                    self.subTest(i=i, line=line),
                    self.assertRaisesRegex(ValueError, "invalid support"),
                ):
                    self.decode([*valid[:i], line, *valid[i + 1 :]])
        for header in (
            self.header.replace("WFAMG1", "WFPCG1"),
            self.header[:-1] + "2",
            "WFAMG1 " + "0" * 64 + " 1",
        ):
            with (
                self.subTest(header=header),
                self.assertRaisesRegex(ValueError, "wrong solver, objective or sweep"),
            ):
                self.decode([header, *valid[1:]])

    def test_duplicate_owner_keys(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            cert._load('{"lo": 2,"lo": 0}')

    def test_published_partition_is_checked_against_proofs(self):
        path = self.root / "bundle.zip"
        files = {
            "field.npy": b"values",
            "request.json": b"request",
            "problem.json": b"objective",
            "FieldModel.lean": b"model",
            "GlobalMinimum.lean": b"minimum",
        }
        receipt = {
            key + "_sha256": cert.digest(data)
            for key, data in zip(
                ("field", "request", "spec", "model", "composition"),
                files.values(),
                strict=True,
            )
        }
        receipt.update(owner_count=4, block_nodes=1)
        owners = []
        for i in range(4):
            name = f"owners/Owner{i:016d}.lean"
            files[name] = str(i).encode()
            owners.append(
                {
                    "lo": i,
                    "hi": i + 1,
                    "proof": name,
                    "sha256": cert.digest(files[name]),
                }
            )

        def validate(entries):
            files["owners.jsonl"] = b"".join(
                json.dumps(owner).encode() + b"\n" for owner in entries
            )
            receipt["proof_sha256"] = cert.digest(files["owners.jsonl"])
            with ZipFile(path, "w") as archive:
                for name, data in files.items():
                    archive.writestr(name, data)
                archive.writestr("receipt.json", json.dumps(receipt))
            cert.check_bundle(path, receipt)

        validate(owners)
        with self.assertRaisesRegex(ValueError, "wrong owner"):
            validate([owners[0] | {"lo": False, "hi": True}, *owners[1:]])
        receipt["block_nodes"] = True
        with self.assertRaisesRegex(ValueError, "incomplete owners"):
            validate(owners)
        receipt["block_nodes"] = 1
        with self.assertRaisesRegex(ValueError, "incomplete owners"):
            validate(owners[:-1])
        for change in (
            {"lo": 0},
            {"hi": 3},
            {"proof": owners[0]["proof"]},
            {"sha256": "0" * 64},
        ):
            with (
                self.subTest(change=change),
                self.assertRaisesRegex(ValueError, "wrong owner partition or proof"),
            ):
                validate([owners[0], owners[1] | change, *owners[2:]])
