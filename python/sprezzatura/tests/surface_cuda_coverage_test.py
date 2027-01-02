"""Comprehensive unit and smoke coverage for sprezzatura.surface_cuda."""

from __future__ import annotations

import ctypes as ct
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import numpy as np
except ImportError as _exc:
    raise unittest.SkipTest("numpy is not installed") from _exc

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python/sprezzatura/src"))

from sprezzatura import EngineError, surface_cuda


class _FakeFunc:
    def __init__(self, impl):
        self._impl = impl
        self.argtypes = None
        self.restype = None
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)
        return self._impl(*args)


class _FakeSurfaceCudaLib:
    """In-process fake CDLL matching libwf_surface_cuda.so v1 ABI."""

    def __init__(self) -> None:
        self.status_override: dict[str, tuple[int, bytes]] = {}
        self.freed: list[int] = []
        self._allocs: list[object] = []
        self.info_payload = {
            "device": 0,
            "cc_major": 8,
            "cc_minor": 6,
            "fp32_to_fp64_ratio": 64,
            "has_cudss": 1,
            "recommended_precision": 2,
            "device_name": b"Fake RTX GPU",
        }
        self.sn_empty = False
        self.sn_partial_fail = False
        self.overlap_flags = (1, 0, 17)
        self.slim_v2_steps = 4

        self.wf_surface_cuda_info = _FakeFunc(self._info)
        self.wf_surface_cuda_free = _FakeFunc(self._free)
        self.wf_cuda_surface_nets_v1 = _FakeFunc(self._surface_nets)
        self.wf_cuda_sheet_lock_v1 = _FakeFunc(self._sheet_lock)
        self.wf_cuda_rasterize_v1 = _FakeFunc(self._rasterize)
        self.wf_cuda_overlap_check_v1 = _FakeFunc(self._overlap)
        self.wf_cuda_lscm_v1 = _FakeFunc(self._lscm)
        self.wf_cuda_fibre_slim_v1 = _FakeFunc(self._fibre_slim)
        self.wf_cuda_slim_v2 = _FakeFunc(self._slim_v2)

    def _maybe_fail(self, op: str, err: ct.Array[ct.c_char]) -> int:
        if op in self.status_override:
            code, msg = self.status_override[op]
            if msg:
                ct.memmove(err, msg, min(len(msg), len(err) - 1))
            return code
        return 0

    def _free(self, ptr: ct.c_void_p) -> None:
        self.freed.append(int(ptr.value or 0))

    def _info(self, device: int, out_p, err, _err_len: int) -> int:
        rc = self._maybe_fail("info", err)
        if rc:
            return rc
        out = out_p._obj
        out.device = device
        out.cc_major = self.info_payload["cc_major"]
        out.cc_minor = self.info_payload["cc_minor"]
        out.fp32_to_fp64_ratio = self.info_payload["fp32_to_fp64_ratio"]
        out.has_cudss = self.info_payload["has_cudss"]
        out.recommended_precision = self.info_payload["recommended_precision"]
        out.device_name = self.info_payload["device_name"]
        return 0

    def _surface_nets(self, inp_p, out_p, err, _err_len: int) -> int:
        out = out_p._obj
        if self.sn_partial_fail:
            buf = (ct.c_double * 3)(1.0, 2.0, 3.0)
            self._allocs.append(buf)
            out.vertices = ct.cast(buf, ct.POINTER(ct.c_double))
            msg = b"partial failure"
            ct.memmove(err, msg, len(msg))
            return 7
        rc = self._maybe_fail("surface_nets", err)
        if rc:
            return rc
        if self.sn_empty:
            out.num_vertices = 0
            out.num_faces = 0
            out.kernel_ms = 0.25
            return 0
        nv, nf = 3, 1
        verts = (ct.c_double * (nv * 3))(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        norms = (ct.c_double * (nv * 3))(0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
        supp = (ct.c_double * nv)(1.0, 0.8, 0.9)
        faces = (ct.c_int32 * (nf * 3))(0, 1, 2)
        self._allocs.extend((verts, norms, supp, faces))
        out.num_vertices = nv
        out.num_faces = nf
        out.vertices = ct.cast(verts, ct.POINTER(ct.c_double))
        out.normals = ct.cast(norms, ct.POINTER(ct.c_double))
        out.observed_support = ct.cast(supp, ct.POINTER(ct.c_double))
        out.faces = ct.cast(faces, ct.POINTER(ct.c_int32))
        out.kernel_ms = 1.5
        return 0

    def _sheet_lock(self, inp_p, out_p, err, _err_len: int) -> int:
        rc = self._maybe_fail("sheet_lock", err)
        if rc:
            return rc
        inp, out = inp_p._obj, out_p._obj
        for i in range(inp.nv):
            for c in range(3):
                out.out_vertices[3 * i + c] = inp.vertices[3 * i + c] + 0.1
                out.out_normals[3 * i + c] = inp.normals[3 * i + c]
            out.out_shifts[i] = 0.25 * (i + 1)
            out.out_ct_gain[i] = 1.5
            out.out_ct_hit[i] = 1 if i % 2 == 0 else 0
            out.out_clamped[i] = 1 if i == 0 else 0
        out.max_abs_delta_sheets = 0.12
        out.pcg_converged = 1
        out.kernel_ms = 2.75
        return 0

    def _rasterize(self, inp_p, out_p, err, _err_len: int) -> int:
        rc = self._maybe_fail("rasterize", err)
        if rc:
            return rc
        inp, out = inp_p._obj, out_p._obj
        total = inp.width * inp.height
        for i in range(total):
            out.out_mask[i] = 1.0 if i < 2 else 0.0
            for c in range(3):
                out.out_xyz[3 * i + c] = float(i + c)
                out.out_normals[3 * i + c] = 1.0 if c == 2 else 0.0
        out.covered_pixels = min(total, 2)
        out.kernel_ms = 0.75
        return 0

    def _overlap(self, inp_p, out_p, err, _err_len: int) -> int:
        rc = self._maybe_fail("overlap", err)
        if rc:
            return rc
        out = out_p._obj
        out.has_overlap, out.budget_exceeded, out.total_pairs = self.overlap_flags
        out.kernel_ms = 0.5
        return 0

    def _lscm(self, inp_p, out_p, err, _err_len: int) -> int:
        rc = self._maybe_fail("lscm", err)
        if rc:
            return rc
        inp, out = inp_p._obj, out_p._obj
        for i in range(inp.nv):
            out.out_uv[2 * i] = float(i)
            out.out_uv[2 * i + 1] = float(i) * 0.5
        out.used_cudss = 1
        out.used_mixed_precision = 1 if inp.precision_mode == 2 else 0
        out.relative_residual = 1e-9
        out.kernel_ms = 3.25
        return 0

    def _fibre_slim(self, inp_p, out_p, err, _err_len: int) -> int:
        rc = self._maybe_fail("fibre_slim", err)
        if rc:
            return rc
        inp, out = inp_p._obj, out_p._obj
        for i in range(inp.nv):
            out.out_uv[2 * i] = float(i) * 2.0
            out.out_uv[2 * i + 1] = float(i) * 3.0
        out.iterations = 12
        out.converged = 1
        out.used_poisson_seed = 0 if inp.seed_uv else 1
        out.used_cudss = 1
        out.used_mixed_precision = 1 if inp.precision_mode != 1 else 0
        out.initial_energy = 10.0
        out.final_energy = 1.25
        out.kernel_ms = 4.5
        return 0

    def _slim_v2(self, inp_p, out_p, err, _err_len: int) -> int:
        rc = self._maybe_fail("slim_v2", err)
        if rc:
            return rc
        inp, out = inp_p._obj, out_p._obj
        nv = inp.xyz_count // 3
        for i in range(nv):
            out.uv[2 * i] = float(i) + 0.5
            out.uv[2 * i + 1] = float(i) - 0.5
        steps = self.slim_v2_steps
        out.iterations = steps
        out.converged = 1
        out.nnz = 42
        out.used_cudss = 0
        out.used_mixed_precision = 1 if inp.precision_mode == 2 else 0
        for s in range(min(steps + 1, out.history_capacity)):
            out.history[s] = 10.0 / (s + 1)
        out.backtracks = 2
        out.accepted = steps
        out.clipped = 1
        out.seconds = 0.042
        return 0


class SurfaceCudaMockTests(unittest.TestCase):
    def setUp(self) -> None:
        surface_cuda._load_surface_cuda.cache_clear()
        self._tmp = tempfile.TemporaryDirectory()
        self.lib_file = Path(self._tmp.name) / "libwf_surface_cuda.so"
        self.lib_file.write_bytes(b"fake-so")
        self.fake = _FakeSurfaceCudaLib()

    def tearDown(self) -> None:
        surface_cuda._load_surface_cuda.cache_clear()
        self._tmp.cleanup()

    def test_library_path_resolution_and_errors(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("WF_SURFACE_CUDA_LIBRARY", None)
            with self.assertRaises(EngineError):
                surface_cuda.surface_cuda_library_path()

        with self.assertRaises(EngineError):
            surface_cuda.surface_cuda_library_path(self._tmp.name)

        with self.assertRaises(FileNotFoundError):
            surface_cuda.surface_cuda_library_path(Path(self._tmp.name) / "missing.so")

        self.assertEqual(
            surface_cuda.surface_cuda_library_path(self.lib_file),
            self.lib_file.resolve(),
        )
        with patch.dict(os.environ, {"WF_SURFACE_CUDA_LIBRARY": str(self.lib_file)}):
            self.assertEqual(
                surface_cuda.surface_cuda_library_path(),
                self.lib_file.resolve(),
            )

    def test_load_invalid_plugin_missing_symbols(self) -> None:
        class _IncompleteLib:
            pass

        with (
            patch.object(ct, "CDLL", return_value=_IncompleteLib()),
            self.assertRaisesRegex(EngineError, "not a valid libwf_surface_cuda"),
        ):
            surface_cuda.surface_cuda_info(library=self.lib_file)

    def test_precision_and_status_helpers(self) -> None:
        self.assertEqual(surface_cuda._prec("auto"), 0)
        self.assertEqual(surface_cuda._prec("fp64"), 1)
        self.assertEqual(surface_cuda._prec("mixed"), 2)
        with self.assertRaises(ValueError):
            surface_cuda._prec("fp16")  # type: ignore[arg-type]

        err = ct.create_string_buffer(b"   ")
        with self.assertRaisesRegex(EngineError, "unknown GPU surface error"):
            surface_cuda._check_status(3, err, "test_op")

    def test_surface_cuda_info_all_precisions_and_error(self) -> None:
        with patch.object(ct, "CDLL", return_value=self.fake):
            for rec_code, expected in (
                (0, "auto"),
                (1, "fp64"),
                (2, "mixed"),
                (99, "auto"),
            ):
                self.fake.info_payload["recommended_precision"] = rec_code
                info = surface_cuda.surface_cuda_info(device=1, library=self.lib_file)
                self.assertEqual(info["device"], 1)
                self.assertEqual(info["cc_major"], 8)
                self.assertEqual(info["cc_minor"], 6)
                self.assertEqual(info["fp32_to_fp64_ratio"], 64)
                self.assertTrue(info["has_cudss"])
                self.assertEqual(info["recommended_precision"], expected)
                self.assertEqual(info["device_name"], "Fake RTX GPU")

            self.fake.status_override["info"] = (2, b"no cuda device")
            with self.assertRaisesRegex(EngineError, "no cuda device"):
                surface_cuda.surface_cuda_info(library=self.lib_file)

    def test_surface_nets_cuda_nonempty_empty_partial_fail_and_validation(self) -> None:
        field = np.zeros((4, 4, 4), dtype=np.float32)
        mask = np.ones((4, 4, 4), dtype=np.float64)

        with self.assertRaises(ValueError):
            surface_cuda.surface_nets_cuda(
                np.zeros((4, 4)), level=0.5, library=self.lib_file
            )
        with self.assertRaises(ValueError):
            surface_cuda.surface_nets_cuda(
                field, mask=np.ones((2, 2, 2)), level=0.5, library=self.lib_file
            )

        with patch.object(ct, "CDLL", return_value=self.fake):
            res = surface_cuda.surface_nets_cuda(
                field,
                mask=mask,
                origin=(1.0, 2.0, 3.0),
                spacing=(0.5, 0.5, 0.5),
                level=0.5,
                newton_steps=3,
                normal_smooth_passes=1,
                require_mask=True,
                max_vertices=100,
                max_faces=200,
                device=0,
                library=self.lib_file,
            )
            self.assertEqual(res["vertices"].shape, (3, 3))
            self.assertEqual(res["normals"].shape, (3, 3))
            self.assertEqual(res["observed_support"].shape, (3,))
            self.assertEqual(res["faces"].shape, (1, 3))
            self.assertEqual(res["kernel_ms"], 1.5)
            self.assertEqual(len(self.fake.freed), 4)

            self.fake.freed.clear()
            self.fake.sn_empty = True
            empty = surface_cuda.surface_nets_cuda(
                field, level=0.5, library=self.lib_file
            )
            self.assertEqual(empty["vertices"].shape, (0, 3))
            self.assertEqual(empty["faces"].shape, (0, 3))
            self.assertEqual(self.fake.freed, [])

            self.fake.sn_empty = False
            self.fake.sn_partial_fail = True
            with self.assertRaisesRegex(EngineError, "partial failure"):
                surface_cuda.surface_nets_cuda(field, level=0.5, library=self.lib_file)
            self.assertEqual(len(self.fake.freed), 1)

    def test_sheet_lock_cuda_optional_inputs_and_error(self) -> None:
        verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        norms = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        field = np.zeros((3, 3, 3))
        ct_vol = np.ones((3, 3, 3))
        prob = np.full((3, 3, 3), 0.7)

        with self.assertRaises(ValueError):
            surface_cuda.sheet_lock_cuda(
                verts, norms, faces.ravel(), field, library=self.lib_file
            )

        with patch.object(ct, "CDLL", return_value=self.fake):
            res1 = surface_cuda.sheet_lock_cuda(
                verts, norms, faces, field, library=self.lib_file
            )
            np.testing.assert_allclose(res1["vertices"], verts + 0.1)
            self.assertEqual(res1["ct_hit"].dtype, np.bool_)
            self.assertEqual(res1["clamped"].dtype, np.bool_)
            self.assertTrue(res1["pcg_converged"])
            self.assertAlmostEqual(res1["max_abs_delta_sheets"], 0.12)

            res2 = surface_cuda.sheet_lock_cuda(
                verts,
                norms,
                faces,
                field,
                ct_volume=ct_vol,
                prob=prob,
                target_level=2.0,
                library=self.lib_file,
            )
            self.assertEqual(res2["shifts"].shape, (3,))
            self.assertAlmostEqual(res2["kernel_ms"], 2.75)

            self.fake.status_override["sheet_lock"] = (4, b"sheet lock failed")
            with self.assertRaisesRegex(EngineError, "sheet lock failed"):
                surface_cuda.sheet_lock_cuda(
                    verts, norms, faces, field, library=self.lib_file
                )

    def test_rasterize_cuda_and_error(self) -> None:
        verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        norms = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
        uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        faces = np.array([[0, 1, 2]], dtype=np.int32)

        with patch.object(ct, "CDLL", return_value=self.fake):
            res = surface_cuda.rasterize_cuda(
                verts,
                norms,
                uv,
                faces,
                min_u=0.0,
                min_v=0.0,
                pitch_um=1.0,
                width=3,
                height=2,
                library=self.lib_file,
            )
            self.assertEqual(res["xyz"].shape, (2, 3, 3))
            self.assertEqual(res["normals"].shape, (2, 3, 3))
            self.assertEqual(res["mask"].shape, (2, 3))
            self.assertEqual(res["covered_pixels"], 2)
            self.assertEqual(res["kernel_ms"], 0.75)

            self.fake.status_override["rasterize"] = (5, b"raster error")
            with self.assertRaisesRegex(EngineError, "raster error"):
                surface_cuda.rasterize_cuda(
                    verts,
                    norms,
                    uv,
                    faces,
                    min_u=0.0,
                    min_v=0.0,
                    pitch_um=1.0,
                    width=3,
                    height=2,
                    library=self.lib_file,
                )

    def test_overlap_check_cuda_and_error(self) -> None:
        faces = np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int32)
        uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])

        with patch.object(ct, "CDLL", return_value=self.fake):
            res = surface_cuda.overlap_check_cuda(
                faces, uv, pair_budget=1000, library=self.lib_file
            )
            self.assertTrue(res["has_overlap"])
            self.assertFalse(res["budget_exceeded"])
            self.assertEqual(res["total_pairs"], 17)

            self.fake.overlap_flags = (0, 1, 1000)
            res2 = surface_cuda.overlap_check_cuda(faces, uv, library=self.lib_file)
            self.assertFalse(res2["has_overlap"])
            self.assertTrue(res2["budget_exceeded"])

            self.fake.status_override["overlap"] = (6, b"")
            with self.assertRaisesRegex(EngineError, "unknown GPU surface error"):
                surface_cuda.overlap_check_cuda(faces, uv, library=self.lib_file)

    def test_lscm_cuda_precisions_validation_and_error(self) -> None:
        verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        pins = np.array([0, 1], dtype=np.int32)
        pin_uv = np.array([[0.0, 0.0], [1.0, 0.0]])

        with self.assertRaises(ValueError):
            surface_cuda.lscm_cuda(
                verts, faces, pins, np.zeros((3, 2)), library=self.lib_file
            )

        with patch.object(ct, "CDLL", return_value=self.fake):
            for mode, expect_mixed in (
                ("auto", False),
                ("fp64", False),
                ("mixed", True),
            ):
                res = surface_cuda.lscm_cuda(
                    verts, faces, pins, pin_uv, precision=mode, library=self.lib_file
                )
                self.assertEqual(res["uv"].shape, (3, 2))
                self.assertTrue(res["used_cudss"])
                self.assertEqual(res["used_mixed_precision"], expect_mixed)
                self.assertAlmostEqual(res["relative_residual"], 1e-9)

            self.fake.status_override["lscm"] = (8, b"lscm singular")
            with self.assertRaisesRegex(EngineError, "lscm singular"):
                surface_cuda.lscm_cuda(
                    verts, faces, pins, pin_uv, library=self.lib_file
                )

    def test_fibre_slim_cuda_with_and_without_seed(self) -> None:
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        grad = np.zeros((1, 2, 3))
        area2 = np.array([1.0])
        seed_uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])

        with patch.object(ct, "CDLL", return_value=self.fake):
            res_no_seed = surface_cuda.fibre_slim_cuda(
                faces, grad, area2, nv=3, precision="auto", library=self.lib_file
            )
            self.assertTrue(res_no_seed["used_poisson_seed"])
            self.assertTrue(res_no_seed["converged"])
            self.assertEqual(res_no_seed["iterations"], 12)
            self.assertAlmostEqual(res_no_seed["final_energy"], 1.25)

            res_seeded = surface_cuda.fibre_slim_cuda(
                faces,
                grad,
                area2,
                nv=3,
                seed_uv=seed_uv,
                precision="fp64",
                library=self.lib_file,
            )
            self.assertFalse(res_seeded["used_poisson_seed"])
            self.assertFalse(res_seeded["used_mixed_precision"])

            self.fake.status_override["fibre_slim"] = (9, b"slim diverged")
            with self.assertRaisesRegex(EngineError, "slim diverged"):
                surface_cuda.fibre_slim_cuda(
                    faces, grad, area2, nv=3, precision="mixed", library=self.lib_file
                )

    def test_slim_v2_cuda_history_and_error(self) -> None:
        xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        seed = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])

        with patch.object(ct, "CDLL", return_value=self.fake):
            for mode in ("auto", "fp64", "mixed"):
                res = surface_cuda.slim_v2_cuda(
                    xyz,
                    faces,
                    seed,
                    max_iterations=10,
                    precision=mode,
                    library=self.lib_file,
                )
                self.assertEqual(res["uv"].shape, (3, 2))
                self.assertEqual(res["iterations"], 4)
                self.assertEqual(res["history"].shape, (5,))
                self.assertEqual(res["nnz"], 42)
                self.assertEqual(res["backtracks"], 2)
                self.assertEqual(res["accepted"], 4)
                self.assertEqual(res["clipped"], 1)
                self.assertAlmostEqual(res["seconds"], 0.042)

            self.fake.slim_v2_steps = 50
            res_cap = surface_cuda.slim_v2_cuda(
                xyz, faces, seed, max_iterations=10, library=self.lib_file
            )
            self.assertEqual(res_cap["history"].shape, (16,))

            self.fake.status_override["slim_v2"] = (10, b"slim_v2 timeout")
            with self.assertRaisesRegex(EngineError, "slim_v2 timeout"):
                surface_cuda.slim_v2_cuda(xyz, faces, seed, library=self.lib_file)

    def test_real_surface_cuda_smoke_if_present(self) -> None:
        real_lib = ROOT / "build/cuda-verify/libwf_surface_cuda.so"
        if not real_lib.is_file():
            self.skipTest("libwf_surface_cuda.so not built")
        try:
            info = surface_cuda.surface_cuda_info(library=real_lib)
        except EngineError:
            self.skipTest("CUDA device unavailable in this environment")
        self.assertIn("device_name", info)
        self.assertIn(info["recommended_precision"], ("auto", "fp64", "mixed"))


if __name__ == "__main__":
    unittest.main()
