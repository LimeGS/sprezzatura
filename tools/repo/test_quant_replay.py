"""Exercise process isolation and product gates with a tiny CLI fixture."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import quant_replay as qr

# Generated products follow the native contracts. This fixture does not infer.
FIXTURE = r"""
import hashlib, json, os, struct, sys
from pathlib import Path

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def output(p, value):
    p.write_text(json.dumps(value))

def flag(name):
    return Path(sys.argv[sys.argv.index("--"+name)+1])

action = sys.argv[1]
root = flag("output")
profile = os.getenv("SPREZZATURA_NN_PRECISION_PROFILE")
if action == "verify":
    assert (root/"field/data/field.npy").exists()
elif action == "run":
    import numpy as np
    recipe = json.loads(flag("config").read_text())
    source = recipe["winding_manifest"] if "winding_manifest" in recipe else recipe["fibres"]["fibre_pairs"]
    assert Path(source).exists()
    field, mesh, flat = [root / path / "data" for path in ("field", "mesh", "flatten")]
    for f in field, mesh, flat:
        f.mkdir(parents=True)
    np.save(field/"field.npy", np.zeros((3, 3, 3)))
    np.save(field/"observed.npy", np.ones((3, 3, 3), bool))
    v = "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
    (mesh/"mesh.obj").write_text(v+"f 1 2 3\n")
    (flat/"uv.obj").write_text(v+"vt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n")
    np.save(flat/"xyz.npy", np.ones((3, 3, 3)))
    np.save(flat/"mask.npy", np.ones((3, 3), bool))
else:
    assert os.environ["SPREZZATURA_NN_PRECISION"] == "bf16"
    conf = json.loads(flag("config").read_text())
    assert conf["batch"] == 1
    device = dict(precision="bf16")
    if profile:
        device["precision_profile_sha256"] = sha(profile)
    ident = dict(checkpoint_sha256=sha(flag("checkpoint")))
    if action == "fibres":
        root.mkdir()
        if profile and conf["air"] == 3:
            print("Qual adaptive BF16 retry",file=sys.stderr)
        output(root/"fibres.json", dict(**device, **ident, windows={"predicted":1}, status="TRACED", worker_exit="clean"))
        (root/"pairs.bin").write_bytes(b"SPZPAIR1"+bytes(32))
        length = 1 if profile and conf["air"] == 1 else 2
        (root/"fibres.bin").write_bytes(b"SPZFIBR1"+struct.pack("<BI6f",0,2,0,0,0,length,0,0))
    elif action == "winding":
        device["surface_input"] = os.environ["SPREZZATURA_NN_SURFACE_INPUT"]
        d = root/"winding-surface"
        manifest = d/"winding_tiles.json"
        windows = 3 if conf["air"] == 2 else 1
        plan = json.loads((d/"PLAN.json").read_bytes())
        if plan["schema"] == "winding-surface-scroll-paged-v1":
            windows = plan["count"]
            for i, expected in enumerate(plan["pages"]):
                page = d/f"windows-{i}.json"
                assert sha(page) == expected
                assert len(json.loads(page.read_bytes())) == min(2048, windows-2048*i)
        air = 1 if conf["air"] == 2 else 0
        sync = {"tile_count":windows,"overlap_edges":1 if windows>1 else 0}
        output(manifest, {"tiles":[],"sync":sync})
        print(json.dumps(dict(status="READY",windows_kept=0,windows=windows,windows_inferred=windows,air_windows=air,sync=sync)))
        if profile and conf["air"] == 3:
            print("Winding adaptive BF16 retry",file=sys.stderr)
        if profile and conf["air"] == 2:
            for _ in range(windows-air):
                print("Winding protected BF16 pass",file=sys.stderr)
        ident.update(provider_sha256=sha(flag("provider")), plan_sha256=sha(d/"PLAN.json"),
                     runtime={"devices":{"cpu":device}})
        output(d/"winding_receipt.json", dict(identity=ident, manifest_sha256=sha(manifest)))
    else:
        raise AssertionError("unexpected command")
"""


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "spaces;here"
        self.root.mkdir()
        self.cli = self.root / "fixture"
        self.cli.write_text("#!" + sys.executable + "\n" + FIXTURE)
        self.cli.chmod(0o700)
        (self.root / "ct").write_bytes(b"ct")
        (self.root / "ck").write_bytes(b"checkpoint")
        self.profile = self.root / "profile"
        self.plan = self.root / "plan"
        self.target = self.root / "results"

    def run_fixture(self, model="qual", air=0, solve=False, plan_input=None, **profile):
        qr.write(
            self.profile,
            {
                "schema": "sprezzatura-precision-v2"
                if profile.get("surface_input") == "raw"
                else "sprezzatura-precision-v1",
                "model": model,
                "device": "cpu",
                "checkpoint_sha256": qr.digest(self.root / "ck"),
                "layers": {"a": {}},
                "status": "validated",
                "side": 64,
                "border": 8,
                **profile,
            },
        )
        plan = {
            "checkpoint": "ck",
            "ct": "ct",
            "stream": {"air": air, "spacing_xyz": [1, 1, 1]},
        }
        if model == "winding" or solve:
            plan.update(
                winding_plan="PLAN.json", recipe={"sheet_step": 1, "surface": {}}
            )
            if model == "winding" and not (self.root / "PLAN.json").exists():
                qr.write(
                    self.root / "PLAN.json",
                    {"schema": "winding-surface-scroll-v1", "windows": []},
                )
        if plan_input is not None:
            plan["surface_input"] = plan_input
        qr.write(self.plan, plan)
        with patch.dict(os.environ, {qr.PROFILE: "ambient-profile-must-not-leak"}):
            return qr.replay(self.cli, self.cli, self.profile, self.plan, self.target)

    def test_candidate_maps(self):
        data = np.zeros((5, 4, 4, 4), np.float32)
        data[1] = np.arange(4)
        data[2] = -1
        raw = self.root / "cube.raw"
        raw.write_bytes(bytes(4**3))
        spec = {
            "tile_sign": -1,
            "overlap_power": 2,
            "recipe": {
                "frame": "local",
                "sheet_step": 2,
                "surface": {"level": 1},
                "grid": {"shape_zyx": [4, 4, 4], "spacing_xyz": [2, 2, 2]},
                "ct": "stale",
                "winding_manifest": "stale",
            },
        }
        report = qr.score_maps(self.cli, spec, raw, data, data, self.target)
        self.assertTrue(report["passed"])
        self.assertEqual(report["penalty"], 0)
        self.assertFalse((self.target / "deployment-profile.json").exists())
        field = report["metrics"]["field"]
        self.assertEqual(field["isolevel_turns"], 0.5)
        self.assertEqual(field["isolevel_side_changes"], 0)
        field["half_turn_exceedances"] = 1
        self.assertIn(
            "field exceeds half a turn",
            qr.violations(report["metrics"], qr.LIMITS["winding"]),
        )
        self.assertEqual(
            report["metrics"]["uv"]["reference_relative_area_error_p95"], 0
        )
        with np.load(self.target / "bf16/tile.npz") as baseline:
            feather = baseline["feather"]
            self.assertEqual(feather[0, 0, 0], 0.125)
        with np.load(self.target / "candidate/tile.npz") as tile:
            np.testing.assert_array_equal(tile["feather"], feather * feather)
            np.testing.assert_allclose(tile["normal_xyz"][..., 0], 1)
            np.testing.assert_allclose(tile["grad_phi_xyz"][..., 0], 0.5)
            np.testing.assert_allclose(tile["grad_phi_xyz"][..., 1:], 0)
            np.testing.assert_allclose(tile["surface_prob"], 0.5)
        # The native mesher assigns equality to the low side of the level.
        files = [
            {
                "field": self.target / arm / "supported.npy",
                "uv": self.target / arm / "uv.npz",
            }
            for arm in ("bf16", "candidate")
        ]
        reference = np.zeros((2, 2, 2))
        reference[0, 0, 0] = 0.5
        candidate = reference.copy()
        candidate[0, 0, 0] += 1e-6
        np.save(files[0]["field"], reference)
        np.save(files[1]["field"], candidate)
        metrics = qr.compare(*files, spec["recipe"])
        self.assertEqual(metrics["field"]["isolevel_side_changes"], 1)
        with self.assertRaisesRegex(ValueError, "single-window"):
            qr.score_maps(self.cli, spec, raw, data, data[1:], self.target)
        spec["overlap_power"] = 3
        with self.assertRaisesRegex(ValueError, "overlap power"):
            qr.score_maps(self.cli, spec, raw, data, data, self.target)
        del spec["overlap_power"]
        spec["tile_sign"] = 0
        with self.assertRaisesRegex(ValueError, "gauge"):
            qr.score_maps(self.cli, spec, raw, data, data, self.target)

    def test_unvalidated_profile_rejected(self):
        qr.write(self.plan, {})
        qr.write(
            self.profile,
            {
                "schema": "sprezzatura-precision-v1",
                "model": "winding",
                "device": "cpu",
                "status": "candidate",
                "layers": {"layer": {}},
            },
        )
        with self.assertRaisesRegex(ValueError, "validated"):
            qr.replay(self.cli, self.cli, self.profile, self.plan, self.target)
        self.assertFalse(self.target.exists())

    def test_observed_retry_fraction(self):
        root = self.root
        (root / "fibres.stderr").write_text("Qual adaptive BF16 retry\n")
        profile = qr.stream_audit(root, "qual", {"windows": {"predicted": 4}})
        (root / "fibres.stderr").write_text("")
        bf16 = qr.stream_audit(root, "qual", {"windows": {"predicted": 4}})
        runs = {"bf16": {"stream_audit": bf16}, "profile": {"stream_audit": profile}}
        policy = {"adaptive": {"threshold": 0.6}, "max_retry": 0.25}
        self.assertEqual(qr.stream_violations(policy, runs), [])
        policy["max_retry"] = 0.2
        self.assertEqual(
            qr.stream_violations(policy, runs), ["adaptive BF16 retry budget"]
        )

    def test_retry_only_not_promoted(self):
        report = self.run_fixture(
            "winding", air=3, adaptive={"threshold": 0.1}, max_retry=0.25
        )
        self.assertIn("no candidate window used", report["violations"])
        self.assertIn("adaptive BF16 retry budget", report["violations"])
        self.assertFalse((self.target / "deployment-profile.json").exists())

    def test_all_retries_even_permissive_budget(self):
        report = self.run_fixture(
            "qual", air=3, solve=True, adaptive={"threshold": 0.1}, max_retry=1
        )
        self.assertIn("no candidate window used", report["violations"])
        self.assertFalse((self.target / "deployment-profile.json").exists())

    def test_overlap_requires_coupled_windows(self):
        report = self.run_fixture("winding", overlap_power=2)
        self.assertIn("unverified non-air overlap", report["violations"])
        self.assertFalse((self.target / "deployment-profile.json").exists())

    def test_confirmed_overlap_with_protection(self):
        report = self.run_fixture("winding", air=2, overlap_power=2, protect_phase=True)
        self.assertTrue(report["passed"])
        audit = report["runs"]["profile"]["stream_audit"]
        self.assertEqual(audit["predicted"], 2)
        self.assertEqual(audit["protected_passes"], 2)
        self.assertEqual(audit["overlap_edges"], 1)
        self.assertTrue((self.target / "deployment-profile.json").exists())

    def test_missing_protection_fails(self):
        report = self.run_fixture("winding", reference_border=2)
        self.assertIn("protected BF16 pass count", report["violations"])
        self.assertFalse((self.target / "deployment-profile.json").exists())

    def test_fibre_drift(self):
        report = self.run_fixture(air=1)
        self.assertFalse(report["passed"])
        self.assertFalse((self.target / "deployment-profile.json").exists())
        self.assertIn("family 0 length_loss_fraction", report["violations"])
        report["metrics"]["fibres"]["families"][0].update(broken_link_fraction=1.0)
        self.assertIn(
            "family 0 broken_link_fraction",
            qr.violations(report["metrics"], qr.LIMITS["qual"]),
        )
        self.assertEqual(report["sha256"]["profile"], qr.digest(self.profile))

    def test_reuse_rejected(self):
        self.assertTrue(self.run_fixture()["passed"])
        self.assertFalse((self.target / "deployment-profile.json").exists())
        with self.assertRaises(FileExistsError):
            qr.replay(self.cli, self.cli, self.profile, self.plan, self.target)

    def test_constrained_solver(self):
        report = self.run_fixture(solve=True)
        self.assertTrue(report["passed"])
        self.assertEqual(
            set(report["metrics"]), {"fibres", "field", "mesh", "uv", "grid"}
        )

    def paged_plan(self, count=1):
        pages = []
        for start in range(0, count, 2048):
            page = self.root / f"windows-{len(pages)}.json"
            qr.write(
                page,
                [
                    {
                        "id": f"w0000_0000_{i:04d}",
                        "lo_zyx": [0, 0, 24 * i],
                        "shape_zyx": [32] * 3,
                    }
                    for i in range(start, min(count, start + 2048))
                ],
            )
            pages.append(qr.digest(page))
        qr.write(
            self.root / "PLAN.json",
            {
                "schema": "winding-surface-scroll-paged-v1",
                "recipe": "atlas-winding-scroll-reduced-v1",
                "ratio": 2,
                "batch": 1,
                "frame": "synthetic",
                "voxel_spacing_um": 8,
                "origin_xyz": [0, 0, 0],
                "count": count,
                "pages": pages,
            },
        )

    def test_paged_winding_replay(self):
        self.paged_plan(2049)
        (self.root / "windows-2.json").write_bytes(b"stale")
        report = self.run_fixture("winding")
        self.assertTrue(report["passed"])
        for arm in ("bf16", "profile"):
            d = self.target / arm / "stream" / "winding-surface"
            for name in ("PLAN.json", "windows-0.json", "windows-1.json"):
                self.assertEqual(
                    (d / name).read_bytes(), (self.root / name).read_bytes()
                )
            self.assertFalse((d / "windows-2.json").exists())

    def test_corrupt_winding_page(self):
        self.paged_plan()
        (self.root / "windows-0.json").write_bytes(b"[{}]")
        with self.assertRaisesRegex(ValueError, "winding page"):
            self.run_fixture("winding")
        self.assertFalse(self.target.exists())

    def test_changed_winding_page_blocks_deployment(self):
        self.paged_plan()
        original = qr.products

        def change_page(root, *args):
            if root.name == "profile":
                path = root.parent / "bf16/stream/winding-surface/windows-0.json"
                path.write_bytes(b"[{}]")
            return original(root, *args)

        with (
            patch.object(qr, "products", change_page),
            self.assertRaisesRegex(ValueError, "changed during replay"),
        ):
            self.run_fixture("winding")
        self.assertFalse((self.target / "deployment-profile.json").exists())

    def test_raw_replay_uses_profile_for_both_arms(self):
        with patch.dict(os.environ, SPREZZATURA_NN_SURFACE_INPUT="scaled"):
            report = self.run_fixture("winding", surface_input="raw")
        self.assertTrue(report["passed"])
        self.assertEqual(report["surface_input"], "raw")
        self.assertEqual(qr.read(self.target / "inputs.json")["surface_input"], "raw")
        for run in report["runs"].values():
            self.assertEqual(run["surface_input"], "raw")

    def test_legacy_profile_uses_scaled_despite_ambient_raw(self):
        with patch.dict(os.environ, SPREZZATURA_NN_SURFACE_INPUT="raw"):
            report = self.run_fixture(
                "winding",
                plan_input="scaled",
                settings={"SPREZZATURA_NN_SURFACE_INPUT": "raw"},
            )
        self.assertEqual(report["surface_input"], "scaled")

    def test_invalid_or_inconsistent_scale_stops_before_replay(self):
        cases = (
            ("winding", {"surface_input": "wrong"}),
            ("winding", {"surface_input": "raw", "schema": "sprezzatura-precision-v1"}),
            ("winding", {"schema": "sprezzatura-precision-v2"}),
            ("winding", {"plan_input": "raw"}),
            ("winding", {"surface_input": "raw", "plan_input": "scaled"}),
            ("winding", {"surface_input": "raw", "output_adapter": {}}),
            (
                "winding",
                {"surface_input": "scaled", "output_adapter": {"surface_input": "raw"}},
            ),
            (
                "winding",
                {
                    "surface_input": "raw",
                    "settings": {"SPREZZATURA_NN_SURFACE_INPUT": "scaled"},
                },
            ),
            ("qual", {"surface_input": "raw"}),
            ("qual", {"plan_input": "raw"}),
        )
        for index, (model, options) in enumerate(cases):
            self.profile = self.root / f"profile-{index}"
            self.plan = self.root / f"plan-{index}"
            with (
                self.subTest(model=model, options=options),
                self.assertRaisesRegex(ValueError, "surface input"),
            ):
                self.run_fixture(model, **options)
            self.assertFalse(self.target.exists())

    def test_wrong_or_missing_receipt_input_blocks_deployment(self):
        original = qr.read

        def read_receipt(path):
            obj = original(path)
            if path.name == "winding_receipt.json" and arm in path.parts:
                device = obj["identity"]["runtime"]["devices"]["cpu"]
                if arm == "bf16":
                    del device["surface_input"]
                else:
                    device["surface_input"] = "scaled"
            return obj

        for arm in ("bf16", "profile"):
            self.profile = self.root / f"profile-{arm}"
            self.plan = self.root / f"plan-{arm}"
            self.target = self.root / f"results-{arm}"
            with (
                self.subTest(arm=arm),
                patch.object(qr, "read", side_effect=read_receipt),
                self.assertRaisesRegex(ValueError, "surface input"),
            ):
                self.run_fixture("winding", surface_input="raw")
            self.assertFalse((self.target / "deployment-profile.json").exists())

    def test_winding_pipeline(self):
        report = self.run_fixture("winding")
        self.assertTrue(report["passed"])
        self.assertEqual(set(report["metrics"]), {"field", "mesh", "uv", "grid"})
        self.assertEqual(
            (self.target / "deployment-profile.json").read_bytes(),
            self.profile.read_bytes(),
        )
        for run in report["runs"].values():
            self.assertEqual(
                [cmd[1] for cmd in run["commands"]], ["winding", "run", "verify"]
            )


if __name__ == "__main__":
    unittest.main()
