import json
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from tools.qualification.compare_sheet_exports import (
    compare,
    digest,
    inspect,
    read,
    sha,
)


class SheetReplay(unittest.TestCase):
    prefix = "component-000000000001"
    tile = prefix + "/tiles/000000000-000000000.npz"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.ref = self.root / "continuous"
        self.resumed = self.root / "resumed"
        self.level = self.resumed / "level-0000"
        self.create()
        shutil.copytree(self.resumed, self.ref)
        self.expected = digest(inspect(self.ref))

    def create(self):
        self.level.mkdir(parents=True)
        export = {
            "schema": "export-sheets-native-v1",
            "route": "native-sheet",
            "implementation_sha256": "c" * 64,
        }

        def write(path, value):
            path.write_text(json.dumps(value))

        write(self.resumed / "EXPORT.json", export)
        solver = {
            "solver": "cuda-slim",
            "backend": "cuda-resident",
            "recipe": "cuda-resident-fp64-v1",
            "precision": "float64",
            "gpu": "test",
            "cudss": "test",
            "source_sha256": "a" * 64,
        }
        settings = {
            "flattening_scope": "sheet",
            "export_tifxyz": True,
            "parameterizer": solver,
        }
        write(
            self.level / "IDENTITY.json",
            {
                "implementation_sha256": export["implementation_sha256"],
                "pitch_um": 1,
                "settings": settings,
                "mesh": "b" * 64,
                "ct": {"source": "test"},
            },
        )
        files = {}
        for name in ("x.tif", "y.tif", "z.tif", "meta.json"):
            path = self.level / self.prefix / "tifxyz" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"payload")
            files[name] = {"bytes": 7, "sha256": sha(path)}
        for name in (
            self.tile,
            "charts/chart-000000000001.npz",
            "CT-SNAPSHOT.sqlite",
            f"{self.prefix}/overview.png",
            f"{self.prefix}/sheet.png",
            f"{self.prefix}/mask.png",
        ):
            path = self.level / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fixture")
        tif = {
            "status": "WRITTEN",
            "partial_geometry": False,
            "surface_cells": 1,
            "path": self.prefix + "/tifxyz",
            "manifest": {"files": files},
        }
        component = {
            "path": self.prefix,
            "counts": {"observed_ct": 2},
            "grid": {"shape_yx": [2, 2], "tile_pixels": 256},
            "tifxyz": tif,
        }
        level = {
            "status": "COMPLETE",
            "usable_render": True,
            "source_mesh_complete": True,
            "requested_tifxyz_complete": True,
            "target_met": True,
            "mapped_faces": 2,
            "source_faces": 2,
            "coverage_fraction": 1,
            "sheet_flatten": {
                "fallback": [],
                "pieces": [{"faces": 2, "aside_faces": 0}],
            },
            "components": [component],
        }
        write(self.level / "LEVEL.json", level)
        write(
            self.resumed / "SHEETS.json",
            {
                "schema": export["schema"],
                "route": export["route"],
                "status": "SHEETS_READY",
                "pitch_um": 1,
                "identity_sha256": sha(self.resumed / "EXPORT.json"),
                "levels": {self.level.name: dict(level, level_value=0)},
                "level_receipts": {self.level.name: sha(self.level / "LEVEL.json")},
            },
        )
        with closing(sqlite3.connect(self.level / "work.sqlite")) as db:
            db.execute(
                "CREATE TABLE files(name TEXT PRIMARY KEY,sha TEXT,bytes INTEGER)"
            )
            for p in self.level.rglob("*"):
                if (
                    p.is_file()
                    and not p.name.startswith("work.sqlite")
                    and p.name != "IDENTITY.json"
                ):
                    db.execute(
                        "INSERT INTO files VALUES (?,?,?)",
                        (
                            p.relative_to(self.level).as_posix(),
                            sha(p),
                            p.stat().st_size,
                        ),
                    )
            db.commit()

    def test_exact_and_changed_committed_ct(self):
        self.assertEqual(
            compare(self.ref, self.resumed, self.expected), inspect(self.ref)
        )
        with self.assertRaisesRegex(ValueError, "separate"):
            compare(self.ref, self.ref, self.expected)
        with self.assertRaisesRegex(ValueError, "frozen"):
            compare(self.ref, self.resumed, "0" * 64)
        (self.level / self.tile).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed product"):
            inspect(self.resumed)
        with closing(sqlite3.connect(self.level / "work.sqlite")) as db:
            db.execute(
                "UPDATE files SET sha=? WHERE name=?",
                (sha(self.level / self.tile), self.tile),
            )
            db.commit()
        with self.assertRaisesRegex(ValueError, "replay changed"):
            compare(self.ref, self.resumed, self.expected)

    def test_reject_aside_faces_even_with_complete_rehashed_receipts(self):
        path = self.level / "LEVEL.json"
        manifest = self.resumed / "SHEETS.json"
        sheets = read(manifest)
        level = read(path)
        for pieces in (
            [],
            [{"faces": 2, "aside_faces": 1}],
            [{"faces": 1, "aside_faces": 0}],
        ):
            level["sheet_flatten"]["pieces"] = pieces
            path.write_text(json.dumps(level))
            sheets["levels"][self.level.name] = dict(level, level_value=0)
            sheets["level_receipts"][self.level.name] = sha(path)
            manifest.write_text(json.dumps(sheets))
            with closing(sqlite3.connect(self.level / "work.sqlite")) as db:
                db.execute(
                    "UPDATE files SET sha=?, bytes=? WHERE name='LEVEL.json'",
                    (sha(path), path.stat().st_size),
                )
                db.commit()
            with (
                self.subTest(pieces=pieces),
                self.assertRaisesRegex(ValueError, "incomplete sheet"),
            ):
                inspect(self.resumed)

    def test_wrong_route_and_partial_status(self):
        p = self.resumed / "SHEETS.json"
        data = read(p)
        for change in (
            {"status": "PAUSED"},
            {"route": "matrix"},
            {"level_receipts": {}},
            {"levels": {}},
        ):
            p.write_text(json.dumps(data | change))
            with self.subTest(change=change), self.assertRaises(ValueError):
                inspect(self.resumed)

    def test_complete_receipt_requires_all_render_products(self):
        for name in ("overview.png", "sheet.png", "mask.png"):
            with closing(sqlite3.connect(self.level / "work.sqlite")) as db:
                db.execute("DELETE FROM files WHERE name=?", (f"{self.prefix}/{name}",))
                db.commit()
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(ValueError, "render product"),
            ):
                inspect(self.resumed)
            shutil.copyfile(
                self.ref / self.level.name / "work.sqlite", self.level / "work.sqlite"
            )

    def test_wrong_backend_and_corrupt_tiff(self):
        p = self.level / "IDENTITY.json"
        data = read(p)
        p.write_text(json.dumps(data).replace("cuda-slim", "flatboi-slim"))
        with self.assertRaisesRegex(ValueError, "CUDA identity"):
            inspect(self.resumed)
        p.write_text(json.dumps(data))
        (self.level / self.prefix / "tifxyz/x.tif").write_bytes(b"tamper")
        with self.assertRaisesRegex(ValueError, "changed product"):
            inspect(self.resumed)
