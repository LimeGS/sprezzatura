"""Unit tests for shared fibre curation benchmark harness helpers."""

from __future__ import annotations

import csv
import json
import pickle
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import bundle_audit
import harness
import identity_audit
import numpy as np
import recover
import scale_audit
import segment_audit
import tifffile
import track
import wsm
from detector import KEEP, REVIEW, UNKNOWN


def _echo_worker(job: tuple) -> tuple:
    return job


class HarnessTests(unittest.TestCase):
    def test_parser_defaults_choices_and_extra_flags(self):
        cli = harness.parser("Stage description")
        cli.add_argument("--sensitivity", action="store_true")
        args = cli.parse_args(
            ["--data", "/tmp/d", "--fields", "/tmp/f", "--out", "/tmp/o"]
        )
        self.assertEqual(args.data, Path("/tmp/d"))
        self.assertEqual(args.fields, Path("/tmp/f"))
        self.assertEqual(args.out, Path("/tmp/o"))
        self.assertEqual(args.workers, 1)
        self.assertFalse(args.sensitivity)

        args = cli.parse_args(
            [
                "--data",
                "/tmp/d",
                "--fields",
                "/tmp/f",
                "--out",
                "/tmp/o",
                "--workers",
                "4",
                "--sensitivity",
            ]
        )
        self.assertEqual(args.workers, 4)
        self.assertTrue(args.sensitivity)

        for bad in ("0", "5"):
            with self.assertRaises(SystemExit):
                cli.parse_args(
                    [
                        "--data",
                        "/tmp/d",
                        "--fields",
                        "/tmp/f",
                        "--out",
                        "/tmp/o",
                        "--workers",
                        bad,
                    ]
                )

    def test_run_cubes_creates_directories_and_maps_jobs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "run"
            args = harness.parser().parse_args(
                [
                    "--data",
                    str(root / "data"),
                    "--fields",
                    str(root / "fields"),
                    "--out",
                    str(out),
                    "--workers",
                    "2",
                ]
            )
            fake_cases = [
                (root / "a.tif", root / "a.nml", "hash-a"),
                (root / "b.tif", root / "b.nml", "hash-b"),
            ]
            with patch.object(harness.dataset, "cases", return_value=fake_cases):
                results = harness.run_cubes(
                    _echo_worker,
                    args,
                    subdirs=[Path("sub/nested"), Path("radius-1.5")],
                    extra=({"r": 2.5},),
                )
            self.assertTrue((out / "sub" / "nested").is_dir())
            self.assertTrue((out / "radius-1.5").is_dir())
            self.assertEqual(len(results), 2)
            self.assertEqual(
                results[0],
                (
                    root / "a.tif",
                    root / "a.nml",
                    "hash-a",
                    root / "fields",
                    out,
                    {"r": 2.5},
                ),
            )
            with (
                patch.object(harness.dataset, "cases", return_value=fake_cases),
                self.assertRaises(FileExistsError),
            ):
                harness.run_cubes(_echo_worker, args)

    def test_length_partition_valid_and_mismatch_errors(self):
        weights = np.array([1.0, 2.5, 3.0, 4.5])
        status = np.array([KEEP, REVIEW, UNKNOWN, KEEP], dtype=np.uint8)
        part = harness.length_partition(weights, status)
        self.assertEqual(list(part), ["keep_um", "review_um", "unknown_um"])
        self.assertAlmostEqual(part["keep_um"], 5.5)
        self.assertAlmostEqual(part["review_um"], 2.5)
        self.assertAlmostEqual(part["unknown_um"], 3.0)

        prefixed = harness.length_partition(
            weights,
            status,
            prefix="multiscale_",
            order=harness.KEEP_UNKNOWN_REVIEW,
        )
        self.assertEqual(
            list(prefixed),
            [
                "multiscale_keep_um",
                "multiscale_unknown_um",
                "multiscale_review_um",
            ],
        )

        bad_status = np.array([KEEP, REVIEW, UNKNOWN, 99], dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "invalid length partition"):
            harness.length_partition(weights, bad_status)

        with self.assertRaisesRegex(ValueError, "invalid length partition"):
            harness.length_partition(weights, status, total=999.0)

    def test_write_archive_persists_common_source_and_extra_arrays(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cube.npz"
            harness.write_archive(
                path,
                local_zyx=np.zeros((3, 3), dtype=np.float32),
                offsets=np.array([0, 3]),
                tree_id=np.array([7]),
                step_um=np.array([1.5]),
                previous=np.array([KEEP, KEEP, UNKNOWN], dtype=np.uint8),
                status=np.array([KEEP, UNKNOWN, UNKNOWN], dtype=np.uint8),
                source={"nodes": np.zeros((3, 2), dtype=int), "origin_zyx": np.ones(3)},
                removed=np.array([False, True, False]),
                custom_score=np.array([0.1, 0.2, 0.3]),
            )
            with np.load(path, allow_pickle=False) as archive:
                expected = {
                    "local_zyx",
                    "offsets",
                    "tree_id",
                    "step_um",
                    "previous",
                    "status",
                    "nodes",
                    "origin_zyx",
                    "removed",
                    "custom_score",
                }
                self.assertEqual(set(archive.files), expected)
                np.testing.assert_array_equal(archive["removed"], [False, True, False])
                np.testing.assert_allclose(archive["custom_score"], [0.1, 0.2, 0.3])

    def test_compare_cohorts_filters_matched_and_all_same_tile(self):
        pairs = [
            {
                "original": {"tile": 1, "assessed": 1, "keep": 1},
                "gradual": {"tile": 1, "assessed": 1, "keep": 0},
            },
            {
                "original": {"tile": 1, "assessed": 1, "keep": 1},
                "gradual": {"tile": 1, "assessed": 0, "keep": 1},
            },
            {
                "original": {"tile": 1, "assessed": 1, "keep": 1},
                "gradual": {"tile": 2, "assessed": 1, "keep": 1},
            },
        ]
        self.assertTrue(harness.matched(pairs[0], "gradual"))
        self.assertFalse(harness.matched(pairs[1], "gradual"))
        self.assertFalse(harness.matched(pairs[2], "gradual"))

        result = harness.compare_cohorts(
            pairs,
            "gradual",
            lambda sample: {"keep": sum(r["keep"] for r in sample)},
        )
        self.assertEqual(list(result), ["matched", "all_same_tile"])
        self.assertEqual(
            result["matched"], {"n": 1, "original": {"keep": 1}, "gradual": {"keep": 0}}
        )
        self.assertEqual(
            result["all_same_tile"],
            {"n": 2, "original": {"keep": 2}, "gradual": {"keep": 1}},
        )

    def test_write_report_writes_four_files_and_envelope(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            metrics = [
                {"cube": "c1", "in_box_um": 10.0, "keep_um": 8.0},
                {"cube": "c2", "in_box_um": 5.0, "keep_um": 4.0},
            ]
            trials = [
                {"cube": "c1", "kind": "original", "tile": 0, "assessed": 1},
                {"cube": "c1", "kind": "switched", "tile": 0, "assessed": 1},
                {"cube": "c1", "kind": "gradual", "tile": 0, "assessed": 1},
                {"cube": "c1", "kind": "extended", "tile": 0, "assessed": 1},
            ]
            pairs = [{row["kind"]: row for row in trials}]
            summary = harness.write_report(
                metrics,
                trials,
                pairs,
                [],
                lambda _pairs, kind: {"kind": kind, "n": len(_pairs)},
                out,
                metadata={"radii": (1, 2)},
            )
            self.assertEqual(
                list(summary),
                [
                    "cubes",
                    "wsm",
                    "radii",
                    "physical_false_positive_rate",
                    "totals",
                    "prior_cases",
                    "switched",
                    "gradual",
                    "extended",
                ],
            )
            self.assertEqual(summary["cubes"], 2)
            self.assertEqual(summary["wsm"], wsm.PIN)
            self.assertIsNone(summary["physical_false_positive_rate"])
            self.assertEqual(summary["totals"], {"in_box_um": 15.0, "keep_um": 12.0})
            self.assertEqual(summary["prior_cases"], 0)

            raw_json = (out / "summary.json").read_text()
            self.assertTrue(raw_json.endswith("\n"))
            self.assertEqual(json.loads(raw_json)["totals"], summary["totals"])

            with (out / "cubes.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(list(rows[0]), ["cube", "in_box_um", "keep_um"])

            with (out / "controls.csv").open() as f:
                ctrl_rows = list(csv.DictReader(f))
            self.assertEqual(len(ctrl_rows), 4)

            with (out / "prior_cases.csv").open() as f:
                reader = csv.DictReader(f)
                self.assertEqual(
                    reader.fieldnames, ["cube", "kind", "tile", "assessed"]
                )
                self.assertEqual(list(reader), [])

    def test_chain_cube_replays_upstream_and_copies_trials(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ct = root / "sample.tif"
            tifffile.imwrite(ct, np.zeros((4, 4, 4), dtype=np.uint8))
            nml = root / "sample.nml"
            fields = root / "fields"
            out = root / "out"
            upstream_calls = []
            upstream_trials = [{"cube": "sample", "keep": 1}]

            def fake_upstream(job, **kwargs):
                upstream_calls.append((job, kwargs))
                return ("base", None, upstream_trials)

            def fake_evaluate(volume, digest, flds, prior, trials, target_out):
                self.assertEqual(volume.shape, (4, 4, 4))
                self.assertEqual(digest, "abc")
                self.assertEqual(flds, fields)
                self.assertEqual(prior, out / "prev" / "sample.npz")
                self.assertEqual(target_out, out)
                trials[0]["keep"] = 0
                return {"cube": "sample", "keep_um": 1.0}

            baseline, metrics, trials = harness.chain_cube(
                (ct, nml, "abc", fields, out),
                "prev",
                fake_upstream,
                fake_evaluate,
                upstream_args=lambda ref: (ref / "extra",),
                upstream_kwargs={"extended": True},
            )
            self.assertEqual(baseline[0], "base")
            self.assertEqual(metrics, {"cube": "sample", "keep_um": 1.0})
            self.assertEqual(trials[0]["keep"], 0)
            # Shallow-copied trials must not mutate upstream's list items.
            self.assertEqual(upstream_trials[0]["keep"], 1)
            self.assertEqual(
                upstream_calls,
                [
                    (
                        (ct, nml, "abc", fields, out / "prev", out / "prev" / "extra"),
                        {"extended": True},
                    )
                ],
            )

    def test_cube_workers_are_picklable(self):
        for module in (
            bundle_audit,
            identity_audit,
            segment_audit,
            scale_audit,
            track,
            recover,
        ):
            self.assertIs(pickle.loads(pickle.dumps(module.cube)), module.cube)


if __name__ == "__main__":
    unittest.main()
