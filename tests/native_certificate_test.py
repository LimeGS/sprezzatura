import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from tools.qualification import native_certificate as cert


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
        files["unlisted.json"] = b"extra"
        with self.assertRaisesRegex(ValueError, "unlisted or missing"):
            validate(owners)
        del files["unlisted.json"]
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

    def test_reference_binds_all_states_and_all_receipts_before_solving(self):
        test = cert.fixtures()["coupled"]
        states = cert.expected_states("WFPCG1", test.model, test.rows, test.fields)
        self.assertEqual([s.report["energy"] for s in states], [48, 30, 24])
        self.assertEqual(
            states[1].payload.splitlines()[2:], [b"0 0 -6 ", b"0 0.375 -0.75 "]
        )
        self.assertEqual(states[2].payload.splitlines()[3], b"0 0.375 -0.75 ")
        sources = cert.proof_sources(test.rows, {"WFPCG1": states})
        pins = {s["path"]: s["sha256"] for s in sources}
        self.assertEqual(len(pins), 6)
        self.assertEqual(pins["input.rows"], cert.digest(test.rows))
        for state in states:
            self.assertEqual(
                pins[f"WFPCG1/{state.generation}"], cert.digest(state.payload)
            )
        self.assertEqual(
            pins["WFPCG1/CURRENT"], cert.digest(states[-1].generation.encode())
        )
        states[1].report["converged"] = True
        changed = cert.proof_sources(test.rows, {"WFPCG1": states})
        self.assertNotEqual(
            pins["native.json"],
            {s["path"]: s["sha256"] for s in changed}["native.json"],
        )
        with self.assertRaisesRegex(ValueError, "wrong PCG step"):
            cert.expected_states(
                "WFPCG1",
                test.model,
                test.rows,
                (test.fields[0], (1, 1.5, 1), test.fields[-1]),
            )

    def test_full_journal_rejects_rehashed_vectors_and_stale_generations(self):
        test = cert.fixtures()["coupled"]
        states = cert.expected_states("WFPCG1", test.model, test.rows, test.fields)
        for state in states:
            (self.root / state.generation).write_bytes(state.payload)
        current = self.root / "CURRENT"
        current.write_text(states[-1].generation)
        cert.check_journal(self.root, states)

        # The last field remains optimal. Even recomputing the generation
        # hash cannot legitimize a changed residual or search direction.
        for i in (2, 3):
            final = states[-1]
            lines = final.payload.splitlines(keepends=True)
            lines[i] = b"0 1 0 \n"
            raw = b"".join(lines)
            forged = self.root / cert.digest(raw)
            (self.root / final.generation).unlink()
            forged.write_bytes(raw)
            current.write_text(forged.name)
            with self.assertRaisesRegex(ValueError, "unexpected checkpoint"):
                cert.check_journal(self.root, states)
            forged.unlink()
            (self.root / final.generation).write_bytes(final.payload)
            current.write_text(final.generation)
        # A valid terminal generation alone cannot stand in for the journal.
        previous = self.root / states[1].generation
        previous.write_bytes(states[1].payload.replace(b"1.5", b"1.6"))
        with self.assertRaisesRegex(ValueError, "state mismatch"):
            cert.check_journal(self.root, states)
        previous.unlink()
        with self.assertRaisesRegex(ValueError, "unexpected checkpoint"):
            cert.check_journal(self.root, states)
        previous.write_bytes(states[1].payload)
        current.write_text(states[1].generation)
        with self.assertRaisesRegex(ValueError, "state mismatch"):
            cert.check_journal(self.root, states)
        with tempfile.TemporaryDirectory() as elsewhere:
            other = Path(elsewhere) / "CURRENT"
            other.write_text(states[-1].generation)
            current.unlink()
            current.symlink_to(other)
            with self.assertRaisesRegex(ValueError, "state mismatch"):
                cert.check_journal(self.root, states)

    def test_native_receipt_and_event_schema_fail_closed(self):
        test = cert.fixtures()["edges"]
        state = cert.expected_states(
            "WFSCHWARZ2 1 2", test.model, test.rows, test.fields
        )[1]
        report, event = state.report, state.event

        def verify(receipt, log, status=0):
            result = subprocess.CompletedProcess([], status, json.dumps(receipt), log)
            cert.check_result(result, report, [event])

        log = json.dumps(event) + "\n"
        verify(report, log)
        bad_fields = (
            {"method": "amg-pcg"},
            {"backend": "cuda"},
            {"precision": "float32"},
            {"coarse_factor": 1},
            {"block_size": True},
            {"blocks": 1},
            {"rows": 2},
            {"iterations": 1.0},
            {"converged": 1},
            {"reason": "maxiter"},
            {"physical_review": "approved"},
            {"rtol": 0.1},
            {"nodes": 4},
            {"energy": 0},
            {"residual_norm": False},
            {"relative_residual": 1},
            {"problem_sha256": "0" * 64},
            {"field": [True, 2, 0]},
            {"field": [1, 2]},
            {"extra": None},
        )
        for change in bad_fields:
            with (
                self.subTest(change=change),
                self.assertRaisesRegex(ValueError, "receipt"),
            ):
                verify(report | change, log)
        with self.assertRaisesRegex(ValueError, "receipt"):
            verify({k: v for k, v in report.items() if k != "coarse_factor"}, log)
        for bad in (
            "",
            log + log,
            json.dumps(event | {"iterations": True}),
            json.dumps(event | {"generation_sha256": "0" * 64}),
        ):
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(ValueError, "notification"),
            ):
                verify(report, bad)
        with self.assertRaisesRegex(ValueError, "native exit"):
            verify(report, log, status=2)
        for token in ("NaN", "Infinity", "-Infinity", "1e9999"):
            with (
                self.subTest(token=token),
                self.assertRaisesRegex(ValueError, "nonfinite"),
            ):
                cert._load('{"energy":' + token + "}")

    def test_grid_residual_includes_all_fixed_edges_and_centre_sample(self):
        test = cert.fixtures()["grid"]
        self.assertEqual(cert.exact_metrics(test.model, test.fields[0]), (151, 441))
        self.assertEqual(cert.exact_metrics(test.model, test.fields[1]), (88, 0))
        altered = (1,) * 7 + (4,)
        self.assertEqual(cert.exact_metrics(test.model, altered), (95, 49))
        # The centre term is invisible at the minimum, but changes both
        # diagnostics off the solution and the prepared objective digest.
        missing = test.model | {"observations": test.model["observations"][:-1]}
        self.assertEqual(cert.exact_metrics(missing, test.fields[1]), (88, 0))
        self.assertEqual(cert.exact_metrics(missing, altered), (94, 36))
        with self.assertRaisesRegex(ValueError, "prepared rows differ"):
            cert.check_input_rows(missing, test.rows)

    def test_published_lean_model_must_match_inputs_and_field(self):
        raw = """def nodeCount : Nat := 3
def rows : List SparseRow := [⟨1, [(0, -1), (1, 1)], 0⟩, ⟨1, [(0, -1), (1, 1)], 2⟩, ⟨2, [(1, -1), (2, 1)], -2⟩]
def values : FieldValues := (.leaf [(1, some (1)), (2, none), (0, none)])
def free (i : Nat) := (values.entry i).2.isNone
def anchors : QField := ⟨fun i => (values.entry i).2.getD 0, 1, by decide⟩
def x : QField := ⟨fun i => (values.entry i).1, 1, by decide⟩
"""
        cert.check_model(raw.encode(), cert.EDGE_SPEC, (1, 2, 0))
        for before, after in (
            ("⟨2, [", "⟨3, ["),
            ("(1, some (1))", "(1, none)"),
            ("(2, none)", "(3, none)"),
            (".1, 1,", ".1, 2,"),
        ):
            with (
                self.subTest(before=before),
                self.assertRaisesRegex(ValueError, "Lean model"),
            ):
                cert.check_model(
                    raw.replace(before, after).encode(), cert.EDGE_SPEC, (1, 2, 0)
                )

    def test_seed_changes_direction_but_preserves_cold_scale_and_minimum(self):
        fixture = cert.fixtures()["seeded"]
        cold = cert.fixtures()["grid"]
        with self.assertRaisesRegex(ValueError, "wrong initial field"):
            cert.expected_states("WFPCG1", fixture.model, fixture.rows, fixture.fields)
        seeded = cert.expected_states(
            "WFPCG1", fixture.model, fixture.rows, fixture.fields, seeded=True
        )
        ordinary = cert.expected_states("WFPCG1", cold.model, cold.rows, cold.fields)
        self.assertEqual(seeded[0].report["energy"], 95)
        self.assertEqual(seeded[0].report["residual_norm"], 7)
        self.assertEqual(seeded[0].report["relative_residual"], 1 / 3)
        self.assertEqual(seeded[1].report, ordinary[1].report)
        self.assertNotEqual(seeded[1].generation, ordinary[1].generation)
        self.assertEqual(seeded[1].payload.splitlines()[-1], b"0 0 0 0 0 0 0 1 ")
        self.assertEqual(ordinary[1].payload.splitlines()[-1], b"0 0 0 0 0 0 0 3 ")
        bad_anchor = ((2,) + fixture.fields[0][1:], fixture.fields[1])
        with self.assertRaisesRegex(ValueError, "wrong hard anchor"):
            cert.expected_states(
                "WFPCG1", fixture.model, fixture.rows, bad_anchor, seeded=True
            )

    def test_original_operands_and_native_receipts_are_rechecked(self):
        def source(name):
            raw = name.encode()
            (self.root / name).write_bytes(raw)
            return {"path": name, "sha256": cert.digest(raw)}

        objective = {
            "sources": [source("initial.wfseed"), source("native.json")],
            "grid": {
                "target": source("target.npy"),
                "weights": source("weights.npy"),
                "ct": {"volume": source("ct.npy")},
            },
        }
        cert.check_sources(self.root, objective)
        for path in self.root.iterdir():
            original = path.read_bytes()
            path.write_bytes(original + b"\x00")
            with (
                self.subTest(name=path.name),
                self.assertRaisesRegex(ValueError, "pinned proof source"),
            ):
                cert.check_sources(self.root, objective)
            path.write_bytes(original)
        cert.check_sources(self.root, objective)
