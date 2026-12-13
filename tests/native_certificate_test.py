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

    def test_rehashed_noncanonical_decimal_is_not_a_native_witness(self):
        for token in ("+2", "2_0", "2.00", "1e-9999"):
            with (
                self.subTest(token=token),
                self.assertRaisesRegex(ValueError, "noncanonical checkpoint value"),
            ):
                self.decode([self.header, f"{token} 3 4 5", "0 0 0 0", "0 3 4 5"])

    def test_even_a_row_with_zero_final_misfit_must_be_bound(self):
        model = cert.COUPLED_SPEC
        cert.check_input_rows(model, cert.COUPLED_ROWS)
        # Reweighting the second row preserves energy and stationarity at
        # the optimum, so checking the solution alone cannot catch the drift.
        rows = model["observations"].copy()
        rows[1] = rows[1] | {"weight": 5}
        altered = model | {"observations": rows}
        self.assertEqual(cert.exact_metrics(altered, [1, 2, -1]), (24, 0))
        with self.assertRaisesRegex(ValueError, "prepared rows differ"):
            cert.check_input_rows(altered, cert.COUPLED_ROWS)
        with self.assertRaisesRegex(ValueError, "incomplete model support"):
            cert.exact_metrics(model, [1, 2])

    def test_weighted_stationarity_across_owners(self):
        model = cert.COUPLED_SPEC
        self.assertEqual(cert.exact_metrics(model, [1, 1.5, 0]), (30, 36))
        self.assertEqual(cert.exact_metrics(model, [1, 2, -1]), (24, 0))
        # Omitting the row crossing the partition would treat [1, 1, -2]
        # as optimal. The complete system detects a residual in both owners.
        partial = model | {"observations": model["observations"][:-1]}
        self.assertEqual(cert.exact_metrics(partial, [1, 1, -2]), (12, 0))
        self.assertEqual(cert.exact_metrics(model, [1, 1, -2]), (48, 288))
        with self.assertRaisesRegex(ValueError, "wrong hard anchor"):
            cert.exact_metrics(model, [0, 2, -1])

    def test_duplicate_owner_keys(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            cert._load('{"lo": 2,"lo": 0}')

    def test_cross_owner_edge_witness_and_perturbation(self):
        model = cert.EDGE_SPEC
        cert.check_input_rows(model, cert.EDGE_ROWS)
        self.assertEqual(cert.exact_metrics(model, [1, 0, 0]), (18, 80))
        self.assertEqual(cert.exact_metrics(model, [1, 2, 0]), (2, 0))
        self.assertEqual(cert.exact_metrics(model, [1, 2, 1]), (4, 8))
        incomplete = model | {"observations": model["observations"][:-1]}
        self.assertEqual(cert.exact_metrics(incomplete, [1, 2, 1]), (2, 0))
        with self.assertRaisesRegex(ValueError, "prepared rows differ"):
            cert.check_input_rows(incomplete, cert.EDGE_ROWS)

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
        files["owners/Owner0000000000000004.lean"] = b"unlisted"
        with self.assertRaisesRegex(ValueError, "unlisted or missing"):
            validate(owners)
        del files["owners/Owner0000000000000004.lean"]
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
