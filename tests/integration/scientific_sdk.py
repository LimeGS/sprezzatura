"""Installed SDK and CLI over a synthetic CT, including verified restart and surface reuse."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import sprezzatura as sp
from sprezzatura.surfaces import Spiral, export_sheets, extract
from winding_field.demo import synthetic


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def snapshot(root: Path) -> dict:
    return {
        p.relative_to(root): (
            p.stat().st_mtime_ns,
            hashlib.sha256(p.read_bytes()).hexdigest(),
        )
        for p in root.rglob("*")
        if p.is_file()
    }


def import_fixture(root: Path, run: Path) -> Path:
    # Classical preparation has no phase predictor. Add an independent analytical
    # cosine channel for the original period-eight synthetic CT, outside that run.
    folder = run / "lasagna"
    manifest = read(folder / "surfaces.lasagna.json")
    for group in manifest["groups"].values():
        group["zarr"] = str(folder / group["zarr"])
    shape = manifest["base_shape_zyx"]
    z, y, x = np.indices(shape)
    phase = x - 0.003 * (y - 16) ** 2 - 0.04 * z
    cosine = root / "cos"
    cosine.mkdir()
    metadata = {
        "zarr_format": 2,
        "shape": shape,
        "chunks": shape,
        "dtype": "|u1",
        "compressor": None,
        "filters": None,
        "fill_value": 0,
        "order": "C",
    }
    (cosine / ".zarray").write_text(json.dumps(metadata))
    values = ((np.cos(phase * np.pi / 4) + 1) * 127).astype("u1")
    (cosine / "0.0.0").write_bytes(values.tobytes())
    manifest["groups"]["cos"] = {
        "zarr": str(cosine),
        "scaledown": 0,
        "channels": ["cos"],
    }
    path = root / "analytical.lasagna.json"
    path.write_text(json.dumps(manifest))
    return path


class ScientificSDK(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.source = synthetic(self.root / "ct.zarr")
        self.job = sp.Reconstruction(
            self.source,
            self.root / "prepared",
            prediction="classical",
            cache=self.root / "cache",
            reserve_gib=0,
            offline=True,
            threads=1,
            seed_stride=4,
            device="cpu",
            field_kernel="native",
            prepared_cache_bytes=0,
            surface_output="atlas",
            sweeps=1,
        )

    def test_reject_unknown_settings_and_fallbacks(self):
        with self.assertRaises(ValueError):
            sp.Reconstruction.from_options(
                {
                    "source": self.source,
                    "output": self.job.workspace,
                    "field_kernl": "native",
                }
            )
        with self.assertRaises(ValueError):
            sp.Reconstruction(self.source, self.job.workspace, roi=(0, 1))
        with self.assertRaises(ValueError):
            sp.Reconstruction(self.source, self.job.workspace, field_kernel="missing")
        multi = sp.Reconstruction(
            self.source,
            self.job.workspace,
            device="cuda:0",
            field_kernel="native",
            field_coarse_factor=2,
            field_colours=8,
            field_local_workers=2,
            field_local_devices="cuda:0,cuda:1",
        )
        self.assertEqual(multi.config["field_local_devices"], ["cuda:0", "cuda:1"])
        with self.assertRaisesRegex(ValueError, "native SLIM"):
            export_sheets(self.root / "mesh", self.root / "bad", stages="uv")
        with self.assertRaisesRegex(ValueError, "CT source"):
            export_sheets(self.root / "mesh", self.root / "bad", solver="lscm")
        self.assertFalse(self.job.workspace.exists())
        self.assertFalse((self.root / "bad").exists())

    def test_science(self):
        root = self.root
        job = self.job
        request = job.config
        request["device"] = "cuda:42"
        self.assertEqual(job.config["device"], "cpu")
        self.assertEqual(sp.Reconstruction.from_config(job.config).config, job.config)
        plan = job.plan()
        with job.open_volume() as volume:
            self.assertEqual(volume.identity, plan["source"])
            self.assertEqual(tuple(volume.shape), (24, 32, 56))
        state = job.prepare()
        self.assertEqual(set(state["stages"]), {"prepare", "fibres"})
        self.assertEqual(sp.Reconstruction.load(job.workspace).config, job.config)
        afv = job.workspace / "fibres/fibres.afv"
        imported = sp.Reconstruction(
            self.source,
            root / "imported",
            cache=root / "cache",
            reserve_gib=0,
            offline=True,
            threads=1,
            device="cpu",
            fibres=afv,
            lasagna_input=import_fixture(root, job.workspace),
            field_kernel="native",
            prepared_cache_bytes=0,
            surface_output="atlas",
        )
        self.assertEqual(set(imported.prepare()["stages"]), {"prepare", "fibres"})
        self.assertEqual(
            read(imported.workspace / "PREPARED.json")["fibre_method"], "external-afv"
        )

        budgeted = sp.GlobalField(root / "budgeted")
        exhausted = budgeted.solve(
            imported, max_sweeps=1, global_rtol=1e-10, kernel="native"
        )
        self.assertEqual(exhausted["reason"], "SWEEP_LIMIT")
        with self.assertRaisesRegex(ValueError, "globally converged"):
            budgeted.verify()
        parent = snapshot(root / "budgeted")
        continued = budgeted.extend_budget(root / "extended", max_sweeps=2)
        self.assertEqual(len(continued["completed_sweeps"]), 2)
        self.assertEqual(snapshot(root / "budgeted"), parent)

        field = sp.GlobalField(root / "field")
        mismatch = sp.Reconstruction.from_config(dict(job.config, seed_stride=2))
        with self.assertRaisesRegex(ValueError, "request differs"):
            field.solve(mismatch, max_sweeps=2, kernel="native")
        self.assertFalse((root / "field").exists())
        paused = field.solve(
            job, max_sweeps=4, global_rtol=1e-3, kernel="native", stop=lambda: True
        )
        self.assertEqual(paused["reason"], "PAUSED")
        self.assertFalse((root / "field/FIELD.json").exists())
        result = field.resume()
        self.assertEqual(result["reason"], "VERIFIED_CONVERGED")
        frozen = snapshot(root / "field")
        verified = field.verify()
        self.assertEqual(verified, result)
        self.assertLessEqual(verified["verification"]["relative_residual"], 1e-3)
        self.assertEqual(
            verified["verification"]["verification_kernel"], "native-host-fp64-v1"
        )
        self.assertFalse(verified["physical_acceptance"])

        from winding_field.cli import main

        text = io.StringIO()
        with redirect_stdout(text):
            self.assertEqual(
                main(["field-converge", str(root / "field"), "--resume"]), 0
            )
        self.assertEqual(json.loads(text.getvalue()), verified)
        target = root / "mesh"
        with self.assertRaisesRegex(ValueError, "separate"):
            extract(field, root / "field/bad", levels=[3.15])
        mesh = extract(field, target, levels=[3.15])
        self.assertEqual(mesh["status"], "MESH_READY")
        self.assertGreater(mesh["levels"][0]["faces"], 0)
        again = extract(field, target, levels=[3.15], resume=True)
        self.assertEqual(again["levels"], mesh["levels"])
        self.check_spiral(field, afv)
        self.assertEqual(snapshot(root / "field"), frozen)
        self.assertFalse((job.workspace / "field").exists())
        self.assertEqual(job.run(resume=True)["status"], "COMPLETE")
        self.assertGreater(read(job.workspace / "FLAT.json")["covered_faces"], 0)
        self.assertTrue(any((job.workspace / "flat").glob("chart-*.png")))
        if SHEETS:
            self.check_sheets(target)
        checkpoint = root / "field/field/CHECKPOINT.json"
        chunk = next(iter(read(checkpoint)["chunks"].values()))
        payload = checkpoint.parent / chunk["path"]
        payload.write_bytes(payload.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            extract(field, root / "tampered", levels=[3.15])
        self.assertFalse((root / "tampered").exists())

    def check_spiral(self, field: sp.GlobalField, afv: Path) -> None:
        root = self.root
        spiral = Spiral(umbilicus=((100.0, 102.0, 60.0), (100.0, 102.0, 190.0)), h=1)
        turn = spiral.extract(
            field,
            root / "spiral",
            turns=(2, 3),
            nth=64,
            min_area_mm2=0,
            smoothing_um=1.0,
        )
        self.assertEqual(turn["status"], "SPIRAL_READY")
        self.assertGreater(turn["kept_area_mm2"], 0)
        for index in (2, 3):
            self.assertTrue((root / f"spiral/turns/turn_{index}/x.tif").is_file())
        corner = Spiral(umbilicus=((20.0, 40.0, 60.0), (20.0, 40.0, 190.0)), h=1)
        correction = corner.correct(
            field,
            root / "correction",
            fibres=afv,
            family="all",
            settings={
                "model": "affine",
                "fibre_step_um": 5.0,
                "fibre_r_min_um": 36.0,
                "lags_um": [4.0, 8.0, 16.0],
                "decision_lag_um": 8.0,
                "bootstrap": 16,
            },
        )
        self.assertEqual(correction["status"], "NO_GAIN")
        with self.assertRaisesRegex(ValueError, "NO_GAIN"):
            corner.extract(
                field, root / "refused", turns=(2, 3), correction=root / "correction"
            )
        self.assertFalse((root / "refused").exists())

    def check_sheets(self, mesh: Path) -> None:
        out = self.root / "sheets"

        def render(stage):
            return export_sheets(
                mesh,
                out,
                solver="lscm",
                scope="patches",
                stages=stage,
                source=self.source if stage == "ct" else None,
                pitch_um=4.0,
                cache=self.root / "cache",
                settings={
                    "tile_size": 32,
                    "disk_reserve_gib": 0.1,
                    "process_tree_gib": 3.0,
                    "memory_gib": 1.0,
                },
            )

        self.assertEqual(render("uv")["status"], "UV_READY_DIAGNOSTIC")
        self.assertEqual(render("ct")["status"], "MATRIX_READY_DIAGNOSTIC")
        self.assertTrue(any(out.rglob("x.tif")))


SHEETS = "--sheets" in sys.argv
if __name__ == "__main__":
    if SHEETS:
        sys.argv.remove("--sheets")
    unittest.main()
