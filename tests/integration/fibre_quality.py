"""Fibre quality benchmark checks; they need numpy and scipy from the science environment."""

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.fibre_quality import (
    curves,
    reference,
    report,
    sheet,
    synth,
)

SCENE = synth.Scene(size=120, sheets=4, seed=3)
TRACERS, PLANTED = synth.tracers(SCENE, fraction=0.25)
REFS = SCENE.reference()


class SheetJumpTest(unittest.TestCase):
    def test_labelled_jumps_equal_the_planted_jumps(self):
        p = sheet.SheetParams()
        self.assertEqual(
            sheet.score_labelled(TRACERS["perfect"], SCENE.winding, p)["sheet_jumps"], 0
        )
        got = sheet.score_labelled(TRACERS["sheet_jumper"], SCENE.winding, p)[
            "sheet_jumps"
        ]
        self.assertEqual(got, PLANTED["sheet_jumper"])

    def test_slow_drift_is_drift_not_a_jump(self):
        p = sheet.SheetParams()
        drift = sheet.score_labelled(TRACERS["drifter"], SCENE.winding, p)
        still = sheet.score_labelled(TRACERS["perfect"], SCENE.winding, p)
        self.assertEqual(drift["sheet_jumps"], 0)
        self.assertGreater(
            drift["drift_wraps_per_1000_vox"], 5 * still["drift_wraps_per_1000_vox"]
        )

    def test_an_undone_excursion_is_not_a_jump(self):
        arc = np.arange(0, 200, 1.0)
        w = np.zeros_like(arc)
        w[100:106] = 1.0  # back on its sheet after 6 voxels
        self.assertEqual(sheet.step_events(w, arc, sheet.SheetParams()), [])
        w[100:] = 1.0
        self.assertEqual(len(sheet.step_events(w, arc, sheet.SheetParams())), 1)

    def test_consensus_finds_the_jumps_without_any_labelling(self):
        cp = sheet.ConsensusParams(sheet_spacing=SCENE.spacing)
        self.assertEqual(
            sheet.consensus_shift(TRACERS["perfect"], cp)["consensus_jumps"], 0
        )
        self.assertEqual(
            sheet.consensus_shift(TRACERS["lane_switcher"], cp)["consensus_jumps"], 0
        )
        got = sheet.consensus_shift(TRACERS["sheet_jumper"], cp)["consensus_jumps"]
        # Recall drops when many neighbours jump at the same place; one in four still gives 90 %.
        self.assertGreaterEqual(got, 0.85 * PLANTED["sheet_jumper"])
        self.assertLessEqual(got, PLANTED["sheet_jumper"])

    def test_consensus_does_not_depend_on_the_curve_order_or_direction(self):
        cp = sheet.ConsensusParams(sheet_spacing=SCENE.spacing)
        curves_ = TRACERS["sheet_jumper"]
        order = np.random.default_rng(5).permutation(len(curves_))
        flipped = [
            curves.Curve(c.id, c.xyz[::-1] if k % 2 else c.xyz, c.family)
            for k, c in enumerate(curves_[i] for i in order)
        ]
        self.assertEqual(
            sheet.consensus_shift(curves_, cp)["consensus_jumps"],
            sheet.consensus_shift(flipped, cp)["consensus_jumps"],
        )

    def test_consensus_workers_give_the_same_result(self):
        cp = sheet.ConsensusParams(sheet_spacing=SCENE.spacing)
        curves_ = TRACERS["sheet_jumper"]
        one, three = (sheet.consensus_shift(curves_, cp, w) for w in (1, 3))
        for key in ("consensus_jumps", "curves_with_most_consensus_jumps"):
            self.assertEqual(one[key], three[key])
        # Partial sums change the rounding of the lengths only.
        self.assertAlmostEqual(
            one["consensus_scored_length_vox"], three["consensus_scored_length_vox"], 6
        )

    def test_field_labelling_samples_a_volume(self):
        z = np.arange(40, dtype=float)[:, None, None] * np.ones((1, 8, 8))
        label = sheet.field_label(z, sheet_step=10.0)
        self.assertAlmostEqual(float(label(np.array([[3.0, 3.0, 25.0]]))[0]), 2.5)
        self.assertTrue(np.isnan(label(np.array([[3.0, 3.0, 80.0]]))[0]))

    def test_consensus_handles_curved_and_inner_core_sheets(self):
        curved = []
        for si, r in enumerate((13.0, 24.0, 35.0, 46.0)):
            rh = r + 2.0
            n_pts = int(np.ceil(3.1 * rh))
            for zi, zv in enumerate(np.linspace(10.0, 110.0, 9)):
                splits = (
                    [(0, n_pts // 2 - 4), (n_pts // 2 + 4, n_pts)]
                    if zi % 2 == 1
                    else [(0, n_pts)]
                )
                for pi, (a, b) in enumerate(splits):
                    th = np.linspace(0.0, 3.1, n_pts)[a:b]
                    xyz = np.stack(
                        [rh * np.cos(th), rh * np.sin(th), np.full_like(th, zv)],
                        axis=1,
                    )
                    curved.append(curves.Curve(f"H-{si}-{zi}-{pi}", xyz, "H"))
            for ti, tv in enumerate(np.linspace(0.1, 3.0, 16)):
                zg = np.linspace(4.0, 116.0, 113)
                xyz = np.stack(
                    [
                        np.full_like(zg, r * np.cos(tv)),
                        np.full_like(zg, r * np.sin(tv)),
                        zg,
                    ],
                    axis=1,
                )
                curved.append(curves.Curve(f"V-{si}-{ti}", xyz, "V"))
        cp = sheet.ConsensusParams(sheet_spacing=11.0)
        clean = sheet.consensus_shift(curved, cp)
        self.assertEqual(clean["consensus_jumps"], 0)
        self.assertGreater(clean["consensus_scored_length_vox"], 0.0)

        th_j = np.linspace(0.0, 3.1, 80)
        r_jump = 26.0 + 11.0 * np.clip((th_j - 1.35) / 0.35, 0.0, 1.0)
        jumper = curves.Curve(
            "JUMPER",
            np.stack(
                [
                    r_jump * np.cos(th_j),
                    r_jump * np.sin(th_j),
                    np.full_like(th_j, 60.0),
                ],
                axis=1,
            ),
            "H",
        )
        with_jump = sheet.consensus_shift([*curved, jumper], cp)
        self.assertEqual(with_jump["consensus_jumps"], 1)
        self.assertIn("JUMPER", with_jump["curves_with_most_consensus_jumps"])

    def test_consensus_detects_endpoint_jumps_symmetrically(self):
        cp = sheet.ConsensusParams(sheet_spacing=SCENE.spacing)
        target_idx = next(i for i, c in enumerate(REFS) if c.id == "H1-4")
        base_xyz = REFS[target_idx].xyz
        for near_end in (False, True):
            case = [curves.Curve(c.id, c.xyz.copy(), c.family) for c in REFS]
            xyz = case[target_idx].xyz.copy()
            s = np.arange(len(xyz), dtype=np.float64) * 0.5
            center = s[-1] - 12.0 if near_end else 12.0
            ramp = np.clip((s - (center - 6.0)) / 12.0, 0.0, 1.0)
            xyz[:, 2] += ramp * SCENE.spacing
            case[target_idx] = curves.Curve("H1-4", xyz, "H")
            fwd = sheet.consensus_shift(case, cp)["consensus_jumps"]
            case_rev = [
                curves.Curve(c.id, c.xyz[::-1].copy(), c.family)
                if c.id == "H1-4"
                else c
                for c in case
            ]
            rev = sheet.consensus_shift(case_rev, cp)["consensus_jumps"]
            self.assertEqual(fwd, 1)
            self.assertEqual(rev, 1)
            self.assertEqual(len(xyz), len(base_xyz))

    def test_sheet_jumper_drift_is_not_inflated_by_jump_ramps(self):
        p = sheet.SheetParams()
        still = sheet.score_labelled(TRACERS["perfect"], SCENE.winding, p)
        jumper = sheet.score_labelled(TRACERS["sheet_jumper"], SCENE.winding, p)
        self.assertLessEqual(
            jumper["drift_wraps_per_1000_vox"],
            1.5 * still["drift_wraps_per_1000_vox"],
        )


class ReferenceTest(unittest.TestCase):
    def test_perfect_trace_covers_and_continues(self):
        r = reference.score(REFS, TRACERS["perfect"], reference.RefParams())
        self.assertGreater(r["coverage"], 0.99)
        self.assertGreater(r["same_chain_continuity"], 0.99)
        self.assertEqual(r["reference_switches"], 0)
        self.assertEqual(r["restarts"], 0)

    def test_lane_switches_are_reference_switches(self):
        r = reference.score(REFS, TRACERS["lane_switcher"], reference.RefParams())
        self.assertGreater(r["reference_switches"], 0)
        self.assertLessEqual(r["reference_switches"], PLANTED["lane_switcher"])

    def test_fragments_cost_continuity_and_reseeds(self):
        r = reference.score(REFS, TRACERS["fragmented"], reference.RefParams())
        self.assertGreater(r["coverage"], 0.99)
        self.assertLess(r["same_chain_continuity"], 0.6)
        self.assertGreater(r["restarts"], len(REFS))

    def test_matched_prefix_is_longest_first_and_reaches_the_target(self):
        p = reference.RefParams()
        prefix = reference.matched_prefix(REFS, TRACERS["perfect"], 0.5, p)
        self.assertGreaterEqual(reference.coverage(REFS, prefix, p), 0.5)
        self.assertLess(len(prefix), len(TRACERS["perfect"]))

    def test_a_fibre_that_reenters_the_crop_is_one_reference(self):
        # A bow that leaves the box through Y = 30 and comes back. The trace stays inside.
        t = np.linspace(0, 60, 241)
        y = 10 + 25 * np.sin(np.pi * t / 60)
        bow = np.c_[t, y, np.full_like(t, 5.0)]
        refs = report.clip([curves.Curve("bow", bow, "H")], (0, 0, 0), (60, 30, 10))
        self.assertEqual(len(refs), 2)
        inside = np.c_[t, np.minimum(y, 29.5), np.full_like(t, 5.0)]
        trace = report.clip([curves.Curve("t", inside, "H")], (0, 0, 0), (60, 30, 10))
        self.assertEqual(len(trace), 1)
        r = reference.score(refs, trace, reference.RefParams())
        self.assertEqual(r["reference_switches"], 0)

    def test_duplicate_annotations_are_one_reference(self):
        t = np.linspace(0, 80, 321)
        z = np.full_like(t, 5.0)
        a = curves.Curve("a", np.c_[t, np.full_like(t, 10.0), z], "H")
        # A second annotation of the same fibre that wanders up to 2.5 voxels aside.
        wander = 10 + 2.5 * np.sin(t / 6)
        b = curves.Curve("b", np.c_[t, wander, z], "H")
        # The trace follows the second annotation, then the first.
        trace = [curves.Curve("t", np.c_[t, np.where(t < 40, wander, 10.0), z], "H")]
        r = reference.score([a, b], trace, reference.RefParams())
        self.assertEqual(r["reference_switches"], 0)


class ReportTest(unittest.TestCase):
    def test_ranking_puts_sheet_jumps_last(self):
        picked = {k: TRACERS[k] for k in ("sheet_jumper", "fragmented", "perfect")}
        result = report.evaluate(picked, 8.64, REFS, SCENE.winding, "truth")
        self.assertEqual(result["ranking"], ["perfect", "fragmented", "sheet_jumper"])
        self.assertIn("| 1 | perfect |", report.markdown(result))

    def test_clip_splits_curves_at_the_box(self):
        c = curves.Curve(
            "a", np.array([[0, 0, 0], [5, 0, 0], [20, 0, 0], [25, 0, 0], [30, 0, 0.0]])
        )
        got = report.clip([c, c], (-1, -1, -1), (10, 1, 1))
        self.assertEqual(len(got), 2)
        self.assertEqual(len(got[0].xyz), 2)

    def test_empty_and_zero_coverage_tracers_rank_last(self):
        miss = [curves.Curve("miss", np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), "H")]
        picked = {
            "empty": [],
            "miss": miss,
            "sheet_jumper": TRACERS["sheet_jumper"],
            "fragmented": TRACERS["fragmented"],
            "perfect": TRACERS["perfect"],
        }
        result = report.evaluate(
            picked, 8.64, REFS, SCENE.winding, "truth", sheet_spacing=SCENE.spacing
        )
        self.assertEqual(
            result["ranking"],
            ["perfect", "fragmented", "sheet_jumper", "miss", "empty"],
        )
        self.assertIsNotNone(result["consensus_floor_on_reference"])
        self.assertEqual(result["consensus_floor_on_reference"]["consensus_jumps"], 0)


class ReaderTest(unittest.TestCase):
    def test_afv_and_json_readers_keep_points_and_family(self):
        pts = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], "<f8")
        with tempfile.TemporaryDirectory() as tmp:
            afv = Path(tmp) / "a.afv"
            db = sqlite3.connect(afv)
            db.execute(
                "CREATE TABLE fibers(id INTEGER, family TEXT, point_count INT, annotation TEXT)"
            )
            db.execute(
                "CREATE TABLE blocks(id INTEGER, fiber_id INT, first_segment INT, points BLOB)"
            )
            db.execute("INSERT INTO fibers VALUES (7,'H',3,'{}')")
            db.execute("INSERT INTO blocks VALUES (1,7,0,?)", (pts[:2].tobytes(),))
            db.execute("INSERT INTO blocks VALUES (2,7,1,?)", (pts[1:].tobytes(),))
            db.commit()
            db.close()
            got = curves.load_any(afv, scale=2.0)
            self.assertEqual(got[0].family, "H")
            np.testing.assert_allclose(got[0].xyz, pts * 2)

            js = Path(tmp) / "t.json"
            js.write_text(
                json.dumps(
                    {"curves": [{"id": "x", "family": "V", "points_xyz": pts.tolist()}]}
                )
            )
            self.assertEqual(curves.load_any(js)[0].length(), 2.0)

            spz = Path(tmp) / "fibres.bin"
            rec = bytes([1]) + np.uint32(3).tobytes() + pts.astype("<f4").tobytes()
            spz.write_bytes(b"SPZFIBR1" + rec + rec)
            got = curves.load_any(spz)
            self.assertEqual([c.family for c in got], ["H", "H"])
            np.testing.assert_allclose(got[1].xyz, pts)

            fibres = Path(tmp) / "eval"
            fibres.mkdir()
            line = [[float(i), 0.0, 0.0] for i in range(40)]
            (fibres / "f.json").write_text(
                json.dumps({"line_points": line, "control_points": []})
            )
            got = curves.load_any(fibres)
            self.assertAlmostEqual(
                got[0].xyz[0, 0], -0.375
            )  # (0 - 1.5) / 4, traced at L0


if __name__ == "__main__":
    unittest.main()
