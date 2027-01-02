"""Exercise the private viewer export without a CT archive or a model."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs_tools"))
from real_ct_preview import ROOT, export_ct, viewer_data


class PrivateViewerChecks(unittest.TestCase):
    def test_refuse_public_output_and_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as scratch:
            work = Path(scratch)
            with self.assertRaisesRegex(ValueError, "outside Git"):
                export_ct(work, ROOT / "docs")
            (work / "assets/ct").mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "outside Git"):
                export_ct(work, work)

    def test_projection_and_missing_samples(self) -> None:
        try:
            import numpy as np
            from PIL import Image
        except ImportError:
            self.skipTest("Run this check in the notebook environment")

        with tempfile.TemporaryDirectory() as scratch:
            work = Path(scratch)
            crop = work / "crop"
            cpu = crop / "cpu"
            prep = cpu / "prepare/complete"
            solve = cpu / "solve/sweep-1"
            partial = work / "partial/sweep-1"
            plan = work / "model/winding/winding-surface"
            bundle = cpu / "products/render/data/tifxyz"
            for path in (prep, solve, partial, plan, bundle / "layers"):
                path.mkdir(parents=True)
            grid = {
                "shape_zyx": [2, 2, 2],
                "spacing_xyz": [1] * 3,
                "origin_xyz": [0] * 3,
            }
            (crop / "cpu-source.json").write_text(json.dumps({"grid": grid}))
            volume = np.arange(8).reshape(2, 2, 2)
            np.save(crop / "ct.npy", volume)
            np.save(prep / "observed.npy", volume > 0)
            np.save(prep / "weights.npy", np.ones_like(volume))
            np.save(prep / "target.npy", np.zeros((*volume.shape, 3)))
            np.save(solve / "field.npy", volume)
            np.save(partial / "field.npy", volume + 1)
            (solve / "receipt.json").write_text('{"relative":0.0}')
            (partial / "receipt.json").write_text('{"relative":1.0}')
            (plan / "winding_tiles.json").write_text('{"tiles":[{"path":"test.npz"}]}')
            np.savez(plan / "test.npz", surface_prob=volume / 8)
            (crop / "cpu-audit.json").write_text('{"max_error_sheets":0.003}')
            (crop / "cpu-audit-result.json").write_text(
                '{"max_error_sheets":0.002,"max_stretch":1,"unobserved_centers":1}'
            )
            (bundle / "meta.json").write_text(
                '{"shape_yx":[1,3],"voxel_um":1,"output_origin_xyz_um":[0,0,0]}'
            )

            def save(name: str, values: list[float]) -> None:
                Image.fromarray(np.array([values], dtype=np.float32)).save(
                    bundle / (name + ".tif")
                )

            save("mask", [0, 1, 1])
            save("x", [-1, 0.5, 1])
            save("y", [-1, 0.25, 1])
            save("z", [-1, 0.75, 1])
            for i in range(3):
                save(f"layers/{i:04}", [np.nan, 0, np.nan])
                save(f"layers/{i:04}-mask", [0, 1, 0])
            data = viewer_data(work)
            json.dumps(data, allow_nan=False)
            self.assertEqual(data["review"], [0, 1])
            self.assertEqual(data["covered"], [0, 1, 1])
            self.assertEqual(data["valid"][0], [0, 1, 0])
            self.assertEqual(data["layers"][0], [None, 0, None])
            self.assertEqual(data["xyz"], [None] * 3 + [0.5, 0.25, 0.75, 1, 1, 1])
            self.assertEqual(data["values"], [None, 4, 7])
            self.assertEqual(data["prob"][7], 0.875)
            self.assertEqual(data["target"], [0] * 8)
            self.assertEqual(data["partial"][7], 8)
            self.assertEqual(data["weights"][0], 1)
            self.assertEqual(data["observed"][0], 0)
            save("layers/0001-mask", [0, 1, 1])
            with self.assertRaisesRegex(ValueError, "mask"):
                viewer_data(work)


class NativeZarrSessionChecks(unittest.TestCase):
    def test_remote_zarr_cache_session_and_tamper_detection(self) -> None:
        import hashlib
        import os
        import threading
        from functools import partial
        from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
        from unittest.mock import patch

        if not os.environ.get("SPREZZATURA_LIBRARY"):
            self.skipTest(
                "Set SPREZZATURA_LIBRARY to run native ZarrCache session checks"
            )
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Run this check with numpy installed")

        src = Path(__file__).resolve().parents[1] / "src"
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
        from sprezzatura import workflow
        from sprezzatura._volume import Volume

        class QuietHandler(SimpleHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

        class FastHTTPServer(ThreadingHTTPServer):
            request_queue_size = 128

        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            group = root / "scan.zarr"
            layer = group / "0"
            layer.mkdir(parents=True)
            attrs = {
                "multiscales": [
                    {
                        "version": "0.4",
                        "axes": [
                            {"name": axis, "unit": "micrometer", "type": "space"}
                            for axis in "zyx"
                        ],
                        "datasets": [
                            {
                                "path": "0",
                                "coordinateTransformations": [
                                    {"type": "scale", "scale": [4.0, 4.0, 4.0]},
                                    {
                                        "type": "translation",
                                        "translation": [0.0, 0.0, 0.0],
                                    },
                                ],
                            }
                        ],
                    }
                ]
            }
            (group / ".zattrs").write_text(json.dumps(attrs))
            (group / ".zgroup").write_text('{"zarr_format":2}')
            shape, chunks = (4, 4, 8), (2, 2, 2)
            data = np.arange(int(np.prod(shape)), dtype=np.uint8).reshape(shape)
            (layer / ".zarray").write_text(
                json.dumps(
                    {
                        "zarr_format": 2,
                        "shape": list(shape),
                        "chunks": list(chunks),
                        "dtype": "|u1",
                        "compressor": None,
                        "filters": None,
                        "fill_value": 0,
                        "order": "C",
                        "dimension_separator": ".",
                    }
                )
            )
            pins = {}
            for cz, cy, cx in np.ndindex(2, 2, 4):
                raw = data[
                    cz * 2 : (cz + 1) * 2, cy * 2 : (cy + 1) * 2, cx * 2 : (cx + 1) * 2
                ].tobytes(order="C")
                (layer / f"{cz}.{cy}.{cx}").write_bytes(raw)
                pins[f"0/{cz}.{cy}.{cx}"] = hashlib.sha256(raw).hexdigest()

            cache = root / "cache"
            lib = workflow._library()

            def forbid_stateless(*_args, **_kwargs):
                raise AssertionError(
                    "Volume.read must not fall back to stateless sz_read_crop_f64_v1"
                )

            with (
                patch.dict(os.environ, {"WF_TEST_ALLOW_LOOPBACK_HTTP": ""}),
                self.assertRaisesRegex(ValueError, "Vesuvius S3|HuggingFace"),
            ):
                Volume("http://127.0.0.1:8080", level=0, cache=cache, offline=True)

            with (
                patch.dict(os.environ, {"WF_TEST_ALLOW_LOOPBACK_HTTP": "1"}),
                patch.object(lib, "sz_read_crop_f64_v1", side_effect=forbid_stateless),
            ):
                with FastHTTPServer(
                    ("127.0.0.1", 0), partial(QuietHandler, directory=str(group))
                ) as server:
                    url = f"http://127.0.0.1:{server.server_port}"
                    th = threading.Thread(target=server.serve_forever, daemon=True)
                    th.start()
                    try:
                        with Volume(url, level=0, cache=cache, offline=False) as vol:
                            np.testing.assert_array_equal(
                                vol.read((0, 0, 0), shape), data, strict=True
                            )
                            self.assertEqual(vol.pins, pins)
                            self.assertEqual(vol.stats["chunks_downloaded"], 16)
                            vol.confirm()
                        self.assertIsNone(vol._session)
                        with self.assertRaisesRegex(ValueError, "closed"):
                            vol.read((0, 0, 0), (2, 2, 2))
                    finally:
                        server.shutdown()
                        th.join()

                with Volume(url, level=0, cache=cache, offline=True) as off:
                    np.testing.assert_array_equal(
                        off.read((0, 0, 0), shape), data, strict=True
                    )
                    self.assertEqual(off.stats["chunks_downloaded"], 0)
                    off.confirm()
                    cached = Path(off.stats["local_root"]) / "0.0.0"
                    saved = cached.read_bytes()
                    cached.write_bytes(bytes(len(saved)))
                    with self.assertRaisesRegex(ValueError, "source chunk changed"):
                        off.confirm()
                    with (
                        Volume(url, level=0, cache=cache, offline=True) as fresh,
                        self.assertRaisesRegex(ValueError, "cached CT object changed"),
                    ):
                        fresh.read((0, 0, 0), (2, 2, 2))
                    cached.write_bytes(saved)


if __name__ == "__main__":
    unittest.main()
