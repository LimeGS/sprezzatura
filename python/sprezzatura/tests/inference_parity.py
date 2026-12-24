"""Compare the command SDK and CLI with the C++ synthetic inference fixtures."""

import hashlib
import itertools
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sprezzatura import commands


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class InferenceParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(scratch.cleanup)
        cls.root = Path(scratch.name) / "static"
        subprocess.run([tiles, "--parity-fixture", cls.root], check=True)

    def test_tiles(self):
        for case, model, config, weights in (
            ("sd2", "sd2", "wide.json", "network"),
            ("fibre-maps", "fibre-maps", "wide.json", "network"),
            ("narrow", "fibre-maps", "windows.json", "network"),
            ("winding", "winding-surface", "ct.json", "weights"),
        ):
            expected = self.root / case / "complete"
            reference = json.loads((expected / "receipt.json").read_bytes())
            options = {
                "provider": tiles,
                "model": model,
                "checkpoint": self.root / weights,
                "config": self.root / config,
            }
            for client in ("cli", "sdk"):
                with self.subTest(case=case, client=client):
                    output = self.root / f"{client}-{case}"
                    if client == "cli":
                        args = [cli, "infer-tiles", "--output", output]
                        for key, value in options.items():
                            args.extend([f"--{key}", value])
                        result = json.loads(subprocess.check_output(args))
                    else:
                        result = commands.infer_tiles(**options, output=output).data
                    self.assertEqual(result["status"], "PREDICTED")
                    actual = output / "complete"
                    receipt = json.loads((actual / "receipt.json").read_bytes())
                    for key in ("tiles", "outputs", "ct_grid"):
                        self.assertEqual(receipt[key], reference[key])
                    self.assertEqual(
                        result.get("qual_fibres"), reference.get("qual_fibres")
                    )
                    for key in (
                        "model",
                        "provider_sha256",
                        "checkpoint_sha256",
                        "ct_sha256",
                        "grid",
                    ):
                        self.assertEqual(
                            receipt["identity"][key], reference["identity"][key]
                        )
                    for path in expected.rglob("*"):
                        if path.is_file() and path.name != "receipt.json":
                            self.assertEqual(
                                digest(actual / path.relative_to(expected)),
                                digest(path),
                            )

    def test_refusals(self):
        config = self.root / "wide.json"
        options = {
            "provider": tiles,
            "model": "fibre-maps",
            "checkpoint": self.root / "network",
            "config": config,
        }
        output = self.root / "sealed"
        commands.infer_tiles(**options, output=output)
        receipt = output / "complete/receipt.json"
        saved = receipt.read_bytes()
        changed = self.root / "changed"
        changed.write_bytes(b"other checkpoint")
        other = {**options, "checkpoint": changed}
        self.assertEqual(
            commands.infer_tiles(**other, output=output, check=False).code, 1
        )
        self.assertEqual(receipt.read_bytes(), saved)
        bad = json.loads(config.read_bytes())
        bad["grid"]["shape_zyx"][0] -= 1
        rejected = self.root / "bad-grid"
        result = commands.infer_tiles(
            **{**options, "config": bad},
            output=rejected,
            config_dir=self.root,
            check=False,
        )
        self.assertEqual(result.code, 1)
        self.assertFalse(rejected.exists())

    def trace(self, case, recipe, *, reject=False):
        config = self.root / f"{case}.json"
        config.write_text(json.dumps(recipe))
        options = {
            "config": config,
            "provider": fibres,
            "checkpoint": self.root / "weights",
            "device": "native",
        }
        outputs = []
        for client in ("cli", "sdk"):
            output = self.root / f"{client}-{case}"
            if client == "cli":
                args = [cli, "fibres", "--output", output]
                for key, value in options.items():
                    args.extend([f"--{key}", value])
                run = subprocess.run(args, check=False, capture_output=True)
                self.assertEqual(run.returncode, int(reject), run.stderr)
                if not reject:
                    result = json.loads(run.stdout)
            else:
                reply = commands.fibres(**options, output=output, check=False)
                self.assertEqual(reply.code, int(reject))
                if not reject:
                    result = reply.data
            if reject:
                self.assertFalse(output.exists())
                continue
            self.assertEqual(result["status"], "TRACED")
            self.assertEqual(Path(result["receipt"]), output / "fibres.json")
            receipt = json.loads((output / "fibres.json").read_bytes())
            self.assertEqual(receipt["schema"], "sprezzatura-fibres-receipt-v1")
            self.assertEqual(receipt["status"], "TRACED")
            self.assertEqual(receipt["worker_exit"], "clean")
            self.assertEqual(receipt["tracer"], recipe["tracer"])
            self.assertEqual(receipt["source_check"], recipe["tracer"] == "qual")
            for key in ("config", "provider", "checkpoint"):
                self.assertEqual(receipt[f"{key}_sha256"], digest(options[key]))
            for key, value in recipe["tracing"].items():
                self.assertEqual(receipt["tracing"][key], value)
            for key in (
                "requested_engine",
                "effective_engine",
                "fibre_totals",
                "windows",
            ):
                self.assertEqual(result[key], receipt[key])
            self.assertEqual(result["requested_engine"], "compile")
            self.assertEqual(result["effective_engine"], "native")
            self.assertEqual(Path(result["fibres"]), output / "fibres.bin")
            data = (output / "fibres.bin").read_bytes()
            self.assertEqual(data[:8], b"SPZFIBR1")
            totals = receipt["fibre_totals"]
            self.assertEqual(receipt["fibres_bytes"], len(data))
            count = totals["vertical"] + totals["horizontal"]
            self.assertEqual(len(data), 8 + 5 * count + 12 * totals["points"])
            pairs = output / "pairs.bin"
            if recipe["tracer"] == "ridge":
                self.assertEqual(Path(result["pairs"]), pairs)
                self.assertEqual(receipt["pairs_bytes"], pairs.stat().st_size)
                self.assertNotIn("bridge_tail", receipt["tracing"])
                self.assertEqual(receipt["pairs"]["lags_um"], [32, 48])
                self.assertEqual(receipt["pairs"]["counts"], [7, 4])
            else:
                self.assertNotIn("pairs", result)
                self.assertNotIn("pairs", receipt)
                self.assertNotIn("pairs_bytes", receipt)
                self.assertFalse(pairs.exists())
                self.assertNotIn("radius_um", receipt["tracing"])
                self.assertGreater(totals["vertical"], 0)
                self.assertGreater(totals["horizontal"], 0)
            # Exclude client binary identity and runtime measurements.
            for key in (
                "binary_sha256",
                "peak_resident_bytes",
                "model_load_seconds",
                "timing",
            ):
                del receipt[key]
            del receipt["windows"]["per_second"]
            pair_data = pairs.read_bytes() if pairs.exists() else None
            outputs.append((receipt, data, pair_data))
        if not reject:
            self.assertEqual(outputs[0], outputs[1])
            return outputs[0]

    def test_tracing(self):
        # NPY v1, without requiring the optional NumPy extra.
        def volume(name, shape, samples):
            path = self.root / f"{name}.npy"
            header = f"{{'descr': '|u1', 'fortran_order': False, 'shape': {shape}, }}"
            path.write_bytes(
                b"\x93NUMPY\x01\x00"
                + struct.pack("<H", 118)
                + header.encode().ljust(117)
                + b"\n"
                + samples
            )
            return str(path)

        base = {
            "schema": "sprezzatura-fibres-v1",
            "spacing_xyz": [8] * 3,
            "engine": "compile",
            "window": 64,
            "border": 16,
            "batch": 1,
            "readers": 1,
            "tracers": 1,
            "trace_block": 512,
            "trace_halo": 0,
        }
        # The 45-degree bend from engine/tests/fibre_stream.cpp.
        bend = bytearray(32**3)
        points = [(x, 6 + max(0, x - 15), 12) for x in range(3, 28)]
        for x, y, z in points:
            bend[(z * 32 + y) * 32 + x] = 255
        ridge = dict(
            base,
            ct=volume("bend", (32, 32, 32), bend),
            tracer="ridge",
            pair_lags_um=[32, 48],
            tracing={
                "schema": "tracing-v1",
                "reach": 1.5,
                "slack": 0.25,
                "lateral": 1,
                "thin_lateral": 0,
                "dedup": 0,
                "bridge_reach": 0,
                "min_length_um": 16,
                "kink_flank_um": 16,
                "kink_degrees": 60,
            },
        )
        receipt, data, pairs = self.trace("bend", ridge)
        self.assertEqual(receipt["ridge_nodes"], 25)
        self.assertEqual(receipt["block_counters"]["kinks"], 0)
        self.assertEqual(struct.unpack_from("<BI", data, 8), (1, 25))
        self.assertEqual(list(struct.iter_unpack("<3f", data[13:])), points)
        self.assertEqual(pairs[:8], b"SPZPAIR1")
        expected = []
        for tag, indices in (
            (1, [0, 4, 8, 12, 15, 18, 21, 24]),
            (257, [0, 6, 12, 17, 22]),
        ):
            for i, j in itertools.pairwise(indices):
                # The bend node already touches a diagonal link: 1 - 1 / 1.25.
                weight = 1 if j < 12 else 0.2
                record = struct.pack("<7fI", *points[i], *points[j], weight, tag)
                expected.append(record)
        self.assertEqual(pairs[8:], b"".join(expected))

        # Crossed Gaussian layers, as in the native scene with 64 air columns.
        lateral = [min((i - x) ** 2 for x in range(8, 128, 12)) for i in range(128)]

        def tubes(z, first):
            dz = min(abs(z - layer) for layer in range(first, 96, 16))
            return [0.9 * math.exp(-d / 8 - dz**2 / 5.12) for d in lateral]

        samples = bytearray()
        for z in range(96):
            vertical = tubes(z, 16)
            for b in tubes(z, 8):
                samples.extend(
                    int(a * 127 + 0.5) if a >= b else 128 + int(b * 127 + 0.5)
                    for a in vertical
                )
                samples.extend(bytes(64))
        qual = dict(
            base,
            ct=volume("crossed", (96, 128, 192), samples),
            tracer="qual",
            tracing={"schema": "tracing-v1", "normal_step": 1, "consensus": False},
        )
        report, _, _ = self.trace("crossed", qual)
        self.assertEqual(report["windows"]["predicted"], 60)
        for name, recipe, invalid in (
            ("schema", ridge, {"schema": "tracing-v2"}),
            ("bridge", ridge, {"bridge_tail": 1}),
            ("ridge-option", ridge, {"normal_step": 1}),
            ("qual-option", qual, {"reach": 2}),
            ("consensus", qual, {"shift_um": 20}),
        ):
            with self.subTest(case=name):
                bad = dict(recipe, tracing=recipe["tracing"] | invalid)
                self.trace(name, bad, reject=True)
        self.trace("qual-pairs", dict(qual, pair_lags_um=[32]), reject=True)

    def test_profiles(self):
        key = "SPREZZATURA_NN_PRECISION_PROFILE"
        for name in ("a", "b"):
            (self.root / name).write_text(name)
        parent = self.root / "b"
        with patch.dict(os.environ, {key: str(parent)}):
            for i, name in enumerate(("a", None, "b", "a")):
                selected = self.root / name if name else None
                engine = "compile" if i % 2 else "eager"
                for command, provider in (
                    (commands.fibres, fibres),
                    (commands.winding, winding),
                ):
                    output = self.root / f"{command.__name__}-{i}"
                    config = {
                        "ct": str(self.root / "ct.npy"),
                        "engine": engine,
                        "batch": 1,
                        "readers": 1,
                    }
                    if command is commands.fibres:
                        config.update(
                            schema="sprezzatura-fibres-v1",
                            spacing_xyz=[8] * 3,
                            window=64,
                            border=16,
                            tracers=1,
                        )
                    else:
                        config.update(schema="sprezzatura-winding-v1", writers=1)
                        folder = output / "winding-surface"
                        folder.mkdir(parents=True)
                        plan = {
                            "schema": "winding-surface-scroll-v1",
                            "recipe": "atlas-winding-scroll-reduced-v1",
                            "ratio": 2,
                            "batch": 1,
                            "voxel_spacing_um": 8,
                            "origin_xyz": [0] * 3,
                            "frame": "synthetic",
                            "windows": [
                                {
                                    "id": "w0_0_0",
                                    "lo_zyx": [0] * 3,
                                    "shape_zyx": [6, 8, 24],
                                }
                            ],
                        }
                        (folder / "PLAN.json").write_text(json.dumps(plan))
                    options = {
                        "config": config,
                        "config_dir": self.root,
                        "output": output,
                        "checkpoint": self.root / "weights",
                        "provider": provider,
                    }
                    result = command(**options, precision_profile=selected).data
                    self.assertEqual(os.environ[key], str(parent))
                    self.assertEqual(result["requested_engine"], engine)
                    receipt = json.loads(Path(result["receipt"]).read_bytes())
                    identity = receipt.get("identity", receipt)
                    self.assertEqual(identity["provider_sha256"], digest(provider))
                    if command is commands.fibres:
                        self.assertIsNone(result["effective_engine"])
                        self.assertIsNone(receipt["effective_engine"])
                        confirmed = command(
                            **{**options, "output": self.root / f"confirmed-{i}"},
                            device="native",
                            precision_profile=selected,
                        ).data
                        self.assertEqual(confirmed["requested_engine"], engine)
                        self.assertEqual(confirmed["effective_engine"], "native")
                        report = json.loads(Path(confirmed["receipt"]).read_bytes())
                        self.assertEqual(report["effective_engine"], "native")
                        self.assertEqual(report["provider_sha256"], digest(provider))
                        self.assertEqual(
                            report["precision_profile_sha256"],
                            digest(selected or parent),
                        )
                    if command is commands.winding:
                        identity = identity["runtime"]["devices"]["cpu"]
                        self.assertEqual(result["effective_engine"], "native")
                        if i == 0:
                            saved = Path(result["receipt"]).read_bytes()
                            self.assertEqual(command(**options, check=False).code, 1)
                            self.assertEqual(
                                Path(result["receipt"]).read_bytes(), saved
                            )
                    self.assertEqual(
                        identity["precision_profile_sha256"], digest(selected or parent)
                    )


if __name__ == "__main__":
    cli, tiles, fibres, winding = map(Path, sys.argv[1:])
    unittest.main(argv=sys.argv[:1])
