"""Independent interpolation differential and saved-grid roundtrip for libwf_ct."""

import hashlib
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sprezzatura import EngineError

fixture = runpy.run_path(str(Path(__file__).with_name("ct_fixture.py")))
candidate = fixture["installed_module"]("sampling")
fixture["installed_module"]("_volume")
commands = fixture["installed_module"]("commands")


def synthetic(folder):
    """Two ZYX chunks, with padding in the outer chunk and an OME transform."""
    layer = fixture["ome_level"](folder)
    (layer / ".zarray").write_text(
        json.dumps(
            {
                "zarr_format": 2,
                "shape": [24, 32, 56],
                "chunks": [32, 32, 32],
                "dtype": "|u1",
                "compressor": None,
                "filters": None,
                "fill_value": 0,
                "order": "C",
                "dimension_separator": ".",
            }
        )
    )
    rng = np.random.default_rng(73041)
    for x in (0, 1):
        (layer / f"0.0.{x}").write_bytes(rng.bytes(32**3))
    return folder


def sample_reference(ct, metadata, points, normals, offsets, *, frame, voxel_um):
    """Scalar trilinear interpolation. Ignore support holes with zero weight."""
    from itertools import product

    output = np.full((len(offsets), *points.shape[:2]), np.nan, dtype="f4")
    origin, spacing = metadata["origin_xyz"], metadata["spacing_xyz"]
    support = metadata.get("support", np.ones_like(ct, dtype=bool))
    for layer, i, j in np.ndindex(output.shape):
        coords = ((points[i, j] + offsets[layer] * normals[i, j] - origin) / spacing)[
            ::-1
        ]
        if not np.all((coords >= 0) & (coords <= np.asarray(ct.shape) - 1)):
            continue
        lo = np.floor(coords).astype(int)
        frac = coords - lo
        total = 0.0
        for shift in product([0, 1], repeat=3):
            weight = float(np.prod(np.where(shift, frac, 1 - frac)))
            if weight == 0:
                continue
            key = tuple(lo + shift)
            if not support[key] or not np.isfinite(ct[key]):
                break
            total += float(ct[key]) * weight
        else:
            output[layer, i, j] = total
    mask = np.isfinite(output)
    return (
        output,
        mask,
        {
            "status": "SAMPLED" if mask.any() else "NO_COVERAGE",
            "sampler_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "frame": frame,
            "voxel_um": voxel_um,
            "ct_origin_xyz": origin,
            "ct_spacing_xyz": spacing,
            "depth_offsets_world": list(offsets),
            "depth_offsets_um": [d * voxel_um for d in offsets],
            "shape_lhw": list(output.shape),
            "valid_samples_per_layer": mask.sum(axis=(1, 2)).tolist(),
            "interpolation": "trilinear",
            "out_of_bounds": "NaN",
            "hole_filling": False,
            "normal_direction": "exported triangle winding; writing face unknown",
            "ink": "NOT_MEASURED",
        },
    )


class Sampling(unittest.TestCase):
    def test_otsu_calibration(self):
        for dtype in (np.float16, np.float32, np.float64, np.uint16):
            with self.subTest(dtype=dtype), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                row = np.arange(5, dtype=dtype)
                if dtype == np.uint16:
                    expected = 1.0  # First of two equal maxima.
                else:
                    row = row * dtype(0.01) + dtype(0.015)
                    # SDK-123: evaluate between-class variance on NumPy's bins.
                    counts, edges = np.histogram(row, bins=256)
                    centers = (edges[:-1] + edges[1:]) / 2
                    counts = counts.astype(np.float32)
                    mass = counts.cumsum()[:-1]
                    rest = counts[::-1].cumsum()[-2::-1]
                    sums = counts * centers
                    left = sums.cumsum()[:-1] / mass
                    right = sums[::-1].cumsum()[-2::-1] / rest
                    expected = float(
                        centers[(mass * rest * (left - right) ** 2).argmax()]
                    )
                ct = np.tile(row, (2, 4, 1))
                np.save(root / "ct.npy", ct)
                config = {
                    "schema": "sprezzatura-native-v1",
                    "frame": "ramp",
                    "calibration": "synthetic",
                    "sheet_step": 1,
                    "grid": {
                        "shape_zyx": ct.shape,
                        "origin_xyz": [0] * 3,
                        "spacing_xyz": [1] * 3,
                    },
                    "ct": "ct.npy",
                }

                def prepare(name, config=config, root=root, **options):
                    commands.scroll_prepare(
                        config=config | options, config_dir=root, output=root / name
                    )

                prepare("auto")
                receipt = json.loads((root / "auto/PREPARE.json").read_bytes())
                self.assertEqual(receipt["threshold"], expected)
                prepare("fixed", threshold=expected)
                for key in ("target.npy", "weights.npy", "observed.npy"):
                    np.testing.assert_array_equal(
                        np.load(root / "auto/complete" / key),
                        np.load(root / "fixed/complete" / key),
                    )
                if dtype != np.uint16:
                    ct.fill(1)
                    ct[..., -1] = np.nextafter(dtype(1), dtype(2))
                    np.save(root / "ct.npy", ct)
                    with self.assertRaisesRegex(
                        EngineError, "repeated CT histogram edge"
                    ):
                        prepare("narrow")
                    self.assertFalse((root / "narrow/PREPARE.json").exists())

    def setUp(self):
        self.shape = (34, 35, 36)
        self.metadata = {
            "frame": "local",
            "voxel_um": 9.6,
            "shape_zyx": self.shape,
            "origin_xyz": [1, 2, 3],
            "spacing_xyz": [2, 3, 4],
        }
        self.grid = {"frame": "local", "voxel_um": 9.6}
        self.ct = np.arange(np.prod(self.shape), dtype=np.uint16).reshape(self.shape)

    def compare(self, ct, points, normals, offsets):
        args = ct, self.metadata, points, normals, offsets
        values, valid, receipt = candidate.sample_ct_stack(
            *args, library=library, **self.grid
        )
        baseline, mask, expected = sample_reference(*args, **self.grid)
        np.testing.assert_array_equal(valid, mask)
        np.testing.assert_array_equal(values, baseline)
        for key, value in receipt.items():
            if key != "sampler_sha256":
                self.assertEqual(value, expected[key])
        print(
            json.dumps(
                {
                    "case": self.id(),
                    "dtype": str(ct.dtype),
                    "samples": int(mask.size),
                    "observed": int(mask.sum()),
                    "max_abs_error": float(
                        np.max(np.abs(values[valid] - baseline[valid]), initial=0)
                    ),
                    "sampler": receipt["sampler_sha256"],
                    "reference": expected["sampler_sha256"],
                }
            )
        )
        return values, valid

    def test_oriented_grid(self):
        rng = np.random.default_rng(521)
        points = rng.random((21, 16, 3)) * (np.array(self.shape[::-1]) - 1)
        points[0, :4] = [[0, 0, 0], [35, 34, 33], [31.5, 31.5, 31.5], [np.nan] * 3]
        points = points * self.metadata["spacing_xyz"] + self.metadata["origin_xyz"]
        normals = rng.normal(size=points.shape)
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        support = rng.random(self.shape) > 0.04
        self.metadata["support"] = support
        for kind in [np.uint8, np.uint16, np.float32, np.float64]:
            ct = self.ct.astype(kind)
            if kind in (np.float32, np.float64):
                ct = rng.normal(size=self.shape).astype(kind)
                ct[31, 31, 31] = np.nan
            stack, mask = self.compare(ct, points, normals, [-0.5, 0, 0.5])
            self.assertTrue(mask.any())
            self.assertFalse(mask[:, 0, 3].any())
            flipped, _, _ = candidate.sample_ct_stack(
                ct,
                self.metadata,
                points,
                -normals,
                [-0.5, 0, 0.5],
                library=library,
                **self.grid,
            )
            np.testing.assert_array_equal(stack, flipped[::-1])

    def test_holes_and_edges(self):
        xyz = np.array(
            [[[1, 2, 3], [1.25, 2, 3], [71, 104, 135], [0, 2, 3], [1, 2, 5]]], float
        )
        n = np.broadcast_to([0, 0, 1], xyz.shape)
        support = np.ones(self.shape, bool)
        support[0, 0, 1] = False
        self.metadata["support"] = support
        values, valid = self.compare(self.ct, xyz, n, [0])
        self.assertEqual(valid.tolist(), [[[True, False, True, False, True]]])
        np.testing.assert_array_equal(values[valid], [0, self.ct[-1, -1, -1], 630])
        self.assertTrue(np.isnan(values[~valid]).all())
        support.fill(False)
        self.assertFalse(self.compare(self.ct, xyz, n, [0])[1].any())

    def test_admission(self):
        xyz = np.zeros((1, 1, 3))
        normal = np.array([[[1.0, 0.0, 0.0]]])
        for change in (
            {"frame": "other"},
            {"voxel_um": 1.0},
            {"spacing_xyz": [0, 1, 2]},
            {"support": self.ct},
            {"shape_zyx": [1, 2, 3]},
        ):
            with self.assertRaises(ValueError):
                candidate.sample_ct_stack(
                    self.ct,
                    self.metadata | change,
                    xyz,
                    normal,
                    [0],
                    library=library,
                    **self.grid,
                )
        for ct, n, offsets in [
            (self.ct, xyz, [0]),
            (self.ct, normal, [np.inf]),
            (self.ct[:, :, ::-1], normal, [0]),
        ]:
            with self.assertRaises(ValueError):
                candidate.sample_ct_stack(
                    ct, self.metadata, xyz, n, offsets, library=library, **self.grid
                )

    def test_crop_gather_matches_dense_across_batches(self):
        rng = np.random.default_rng(322)
        # Exceed the native query batch. Probe the final face, holes, asymmetric
        # chunks and singleton reads, including non-native byte order and NaNs.
        shape = (35, 37, 66)
        ct = rng.standard_normal(shape)
        ct[31, 31, 31] = np.nan
        meta = self.metadata | {"shape_zyx": shape}
        origin = np.array(meta["origin_xyz"], dtype=float)
        spacing = np.array(meta["spacing_xyz"], dtype=float)
        p = rng.random((257, 256, 3)) * (np.array(shape[::-1]) - 1)
        p[-1, :4] = [[65, 36, 34], [31, 31, 31], [np.nan] * 3, [31.5, 0, 0]]
        p = p * spacing + origin
        n = np.zeros_like(p)
        n[..., 2] = 1.0
        offsets = np.array([-0.5, 0.0, 8.0])
        expected, mask, _ = candidate.sample_ct_stack(
            ct, meta, p, n, offsets, library=library, **self.grid
        )
        test = self

        class Volume:
            dtype = np.dtype(">f8")
            shape = ct.shape
            chunks = (17, 19, 32)

            def read(self, lo, hi):
                for a, b, limit in zip(lo, hi, self.shape, strict=True):
                    test.assertTrue(0 <= a < b <= limit and b - a <= 33)
                return ct[tuple(map(slice, lo, hi))].astype(self.dtype)

        volume = Volume()
        args = p, n, offsets, origin, spacing, library, candidate._sha(library)
        values, valid = candidate._sample_native_blocks(volume, *args)
        np.testing.assert_array_equal(valid, mask)
        np.testing.assert_array_equal(values, expected)
        self.assertTrue(valid[1, -1, 0])
        self.assertFalse(valid[1, -1, 1:3].any())

        class Broken(Volume):
            def read(self, lo, hi):
                raise OSError("CT transport failed")

        with self.assertRaisesRegex(OSError, "CT transport failed"):
            candidate._sample_native_blocks(Broken(), *args)
        with self.assertRaisesRegex(ValueError, "changed sampler"):
            candidate._sample_native_blocks(volume, *args[:-1], "wrong")
        n[-1, 0] = 0
        with self.assertRaisesRegex(ValueError, "invalid native CT crop request"):
            candidate._sample_native_blocks(Broken(), *args)

    def test_dense_crop_rejects_bad_reader_and_changed_sampler(self):
        class Volume:
            dtype = np.dtype("u2")
            shape = (8, 8, 8)
            chunks = (4, 4, 4)
            returned_dtype = np.dtype("u1")

            def read(self, lo, hi):
                return np.zeros(tuple(np.subtract(hi, lo)), dtype=self.returned_dtype)

        volume = Volume()
        args = (
            volume,
            np.array([[[1.0, 1.0, 1.0], [4.0, 4.0, 4.0]]]),
            np.array([[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]]),
            np.array([0.0]),
            np.zeros(3),
            np.ones(3),
            library,
        )
        with self.assertRaisesRegex(ValueError, "wrong crop"):
            candidate._sample_blocks(*args, candidate._sha(library))
        volume.returned_dtype = volume.dtype
        with self.assertRaisesRegex(ValueError, "sampler changed"):
            candidate._sample_blocks(*args, "wrong")

    def test_tiled_zarr_local_and_http(self):
        import threading
        from functools import partial
        from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            source = Path(synthetic(directory / "scan"))
            paths = [source / "0" / f"0.0.{k}" for k in (0, 1)]
            ct = np.concatenate(
                [np.fromfile(path, dtype="u1").reshape(32, 32, 32) for path in paths],
                axis=2,
            )[:24, :, :56]
            meta = {
                "frame": "synthetic",
                "voxel_um": 4,
                "origin_xyz": [5, 10, 20],
                "spacing_xyz": [1, 1, 1],
                "shape_zyx": list(ct.shape),
            }
            grid = {"frame": "synthetic", "voxel_um": 4}
            rng = np.random.default_rng(821)
            p = rng.random((15, 10, 3)) * [55, 31, 23]
            p[0, :5] = [
                [0, 0, 0],
                [31.5, 12, 12],
                [55, 31, 23],
                [np.nan] * 3,
                [-1, 11, 11],
            ]
            p += meta["origin_xyz"]
            n = rng.normal(size=p.shape)
            n /= np.linalg.norm(n, axis=-1, keepdims=True)
            offsets = [-1, 0, 2.25]
            expected, mask, _ = sample_reference(ct, meta, p, n, offsets, **grid)
            pins = {
                "0/" + path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in paths
            }

            def check(location, **opts):
                values, valid, receipt = candidate.sample_zarr(
                    location,
                    meta,
                    p,
                    n,
                    offsets,
                    library=library,
                    cache=directory / "cache",
                    **grid,
                    **opts,
                )
                np.testing.assert_array_equal(valid, mask)
                np.testing.assert_array_equal(values, expected)
                self.assertEqual(receipt["zarr"]["chunks_sha256"], pins)
                print(
                    json.dumps(
                        {
                            "case": self.id(),
                            "remote": location != source,
                            "offline": opts.get("offline", False),
                            "samples": int(mask.size),
                            "observed": int(mask.sum()),
                            "max_abs_error": 0.0,
                            "pins": pins,
                        }
                    )
                )

            # Each depth and chunk group must reuse one library binding.
            with (
                patch.object(
                    candidate, "_stack_kernel", wraps=candidate._stack_kernel
                ) as load,
                patch.object(candidate, "_sha", wraps=candidate._sha) as digest,
            ):
                check(source, native_crops=False)
            self.assertEqual(load.call_count, 1)
            self.assertEqual(digest.call_count, 2)
            check(source, native_crops=True)
            with self.assertRaisesRegex(ValueError, "physical geometry"):
                candidate.sample_zarr(
                    source,
                    meta | {"origin_xyz": [0, 0, 0]},
                    p,
                    n,
                    offsets,
                    library=library,
                    cache=directory / "cache",
                    **grid,
                )
            with self.assertRaisesRegex(ValueError, "credentials"):
                check("https://user:pass@example.invalid/test")
            import os

            with patch.dict(os.environ, {"WF_TEST_ALLOW_LOOPBACK_HTTP": "1"}):
                with ThreadingHTTPServer(
                    ("127.0.0.1", 0),
                    partial(SimpleHTTPRequestHandler, directory=str(source)),
                ) as server:
                    url = f"http://127.0.0.1:{server.server_port}"
                    thread = threading.Thread(target=server.serve_forever)
                    thread.start()
                    try:
                        check(url)
                    finally:
                        server.shutdown()
                        thread.join()
                check(url, offline=True)
                check(url, offline=True, native_crops=True)

                cached = next((directory / "cache").rglob("0.0.0"))
                cached.write_bytes(bytes(cached.stat().st_size))
                with self.assertRaisesRegex(ValueError, "cached CT object changed"):
                    check(url, offline=True)

            sample = candidate._sample_native_blocks

            def mutate(*args):
                result = sample(*args)
                paths[0].write_bytes(bytes(32**3))
                return result

            with (
                patch.object(candidate, "_sample_native_blocks", mutate),
                self.assertRaisesRegex(ValueError, "source chunk changed"),
            ):
                check(source)

    def test_zarr_exact_boundary_needs_only_positive_weight_chunks(self):

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = Path(synthetic(root / "scan"))
            (source / "0/0.0.1").unlink()
            meta = {
                "frame": "world",
                "voxel_um": 4,
                "origin_xyz": [5, 10, 20],
                "spacing_xyz": [1, 1, 1],
            }
            (root / "meta.json").write_text(json.dumps(meta))
            args = [
                "--grid",
                str(root / "grid.npz"),
                "--zarr",
                str(source),
                "--cache",
                str(root / "cache"),
                "--ct-metadata",
                str(root / "meta.json"),
                "--depth-offsets",
                "0",
                "--frame",
                "world",
                "--voxel-um",
                "4",
                "--library",
                str(library),
                "--output",
            ]

            def grid(x):
                np.savez(
                    root / "grid.npz",
                    points_xyz=np.array([[[x + 5, 18.0, 26.0]]]),
                    normals_xyz=np.array([[[0.0, 0.0, 1.0]]]),
                    valid=np.ones((1, 1), bool),
                )

            grid(31.0)
            candidate.main(["--native-crops", *args, str(root / "native")])
            native = json.loads((root / "native/receipt.json").read_text())
            self.assertEqual(native["backend"], "wf_ct_crop_stack_v1")
            self.assertEqual(list(native["zarr"]["chunks_sha256"]), ["0/0.0.0"])
            candidate.main(["--no-native-crops", *args, str(root / "blocks")])
            blocks = json.loads((root / "blocks/receipt.json").read_text())
            self.assertEqual(blocks["backend"], "wf_ct_stack_v1")
            self.assertEqual(
                blocks["zarr"]["chunks_sha256"], native["zarr"]["chunks_sha256"]
            )
            candidate.main([*args, str(root / "integer")])
            receipt = json.loads((root / "integer/receipt.json").read_text())
            self.assertEqual(receipt["backend"], "wf_ct_crop_stack_v1")
            self.assertEqual(list(receipt["zarr"]["chunks_sha256"]), ["0/0.0.0"])
            with np.load(root / "integer/ct_stack.npz") as stack:
                actual = stack["values"][0, 0, 0]
                expected = np.fromfile(source / "0/0.0.0", dtype="u1").reshape(
                    32, 32, 32
                )[6, 8, 31]
                self.assertEqual(actual, expected)
            grid(31.5)
            with self.assertRaisesRegex(FileNotFoundError, "missing local CT chunk"):
                candidate.main([*args, str(root / "fractional")])
            self.assertFalse((root / "fractional").exists())
            with self.assertRaisesRegex(FileNotFoundError, "missing local CT chunk"):
                candidate.main(["--native-crops", *args, str(root / "failed")])
            self.assertFalse((root / "failed").exists())

    def test_saved_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            y, x = np.indices((7, 7))
            valid = x + y <= 6
            p = np.stack((x + 1, y + 2, np.full_like(x, 7)), axis=2).astype(float)
            n = np.zeros_like(p)
            n[:, :, 2] = 1
            p[~valid] = n[~valid] = np.nan
            np.savez(root / "grid.npz", points_xyz=p, normals_xyz=n, valid=valid)
            np.save(root / "ct.npy", self.ct)
            (root / "ct.json").write_text(json.dumps(self.metadata))
            args = [
                "--grid",
                str(root / "grid.npz"),
                "--ct",
                str(root / "ct.npy"),
                "--ct-metadata",
                str(root / "ct.json"),
                "--depth-offsets",
                "-4",
                "0",
                "4",
                "--frame",
                "local",
                "--voxel-um",
                "9.6",
                "--library",
                str(library),
                "--output",
                str(root / "out"),
            ]
            candidate.main(args)
            with np.load(root / "out/ct_stack.npz") as saved:
                diff, mask, _ = sample_reference(
                    self.ct, self.metadata, p, n, [-4, 0, 4], **self.grid
                )
                np.testing.assert_array_equal(saved["values"], diff)
                np.testing.assert_array_equal(saved["valid"], mask)
                np.testing.assert_array_equal(
                    saved["depth_offsets_um"], [-38.4, 0, 38.4]
                )
            receipt = json.loads((root / "out/receipt.json").read_bytes())
            source = (fixture["SRC"] / "sprezzatura/sampling.py").read_bytes()
            self.assertEqual(
                receipt["source_sha256"], hashlib.sha256(source).hexdigest()
            )
            self.assertFalse(receipt["physical_acceptance"])
            with self.assertRaises(FileExistsError):
                candidate.main(args)
            np.savez(root / "grid.npz", points_xyz=p, normals_xyz=n, valid=~valid)
            with self.assertRaisesRegex(ValueError, "coverage"):
                candidate.main(args)


if __name__ == "__main__":
    library = Path(sys.argv.pop(1))
    unittest.main()
