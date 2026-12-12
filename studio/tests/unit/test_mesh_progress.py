"""Mesh monitoring reports tile progress, ETA and the frozen request, never per-mesh work."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from studio_api.services import mesh_progress


class Reader:
    def __init__(self, root: Path):
        self.root = root

    def read(self, relative):
        path = self.root / relative
        return json.loads(path.read_text()) if path.is_file() else {}


def run_with(levels, *, step=1.0):
    return SimpleNamespace(frozen_request={"parameters": {"levels": levels, "geometry": {"sheet_step": step}}})


def attempt(state="RUNNING"):
    return SimpleNamespace(id="attempt-1", state=state)


def test_tile_progress_and_eta_come_from_status_cursor(tmp_path):
    reader = Reader(tmp_path)
    (tmp_path / "STATUS.json").write_text(json.dumps({"status": "EXTRACTING", "next_tile": 8, "total_tiles": 32}))
    first = mesh_progress.project(reader, run_with([-1.0]), attempt(), now=100.0, sample_key=("t", "a"))
    assert first["phase"] == "Extracting tiles"
    assert (first["completed"], first["total"], first["unit"]) == (8, 32, "tiles")
    assert first["eta_seconds"] is None

    (tmp_path / "STATUS.json").write_text(json.dumps({"status": "EXTRACTING", "next_tile": 13, "total_tiles": 32}))
    second = mesh_progress.project(reader, run_with([-1.0]), attempt(), now=105.0, sample_key=("t", "a"))
    assert second["rate_per_second"] == 1.0
    assert second["eta_seconds"] == 19.0


def test_publishing_phase_is_distinct_from_extraction(tmp_path):
    reader = Reader(tmp_path)
    (tmp_path / "STATUS.json").write_text(json.dumps({"status": "EXTRACTING", "next_tile": 32, "total_tiles": 32}))
    body = mesh_progress.project(reader, run_with([0.0]), attempt(), now=100.0, sample_key=None)
    assert body["phase"] == "Publishing mesh files" and body["finished"] is False


def test_finished_receipt_lists_requested_and_empty_meshes(tmp_path):
    reader = Reader(tmp_path)
    (tmp_path / "STATUS.json").write_text(json.dumps({"status": "MESH_READY", "next_tile": 32, "total_tiles": 32}))
    (tmp_path / "MESH.json").write_text(
        json.dumps(
            {
                "status": "MESH_READY",
                "levels": [
                    {"id": 0, "level": -2.384995977083842, "faces": 12, "vertices": 8, "components": 1},
                    {"id": 1, "level": 0.0, "faces": 0, "vertices": 0, "components": 0},
                ],
            }
        )
    )
    body = mesh_progress.project(
        reader, run_with([-2.0, 0.0], step=1.192497988541921), attempt("EXITED"), now=200.0, sample_key=None
    )
    assert body["finished"] is True and body["phase"] == "Finished"
    assert body["completed"] == body["total"] == 32
    assert [row["phi"] for row in body["requested"]] == [-2.0, 0.0]
    assert body["requested"][0]["w"] == -2.0 / 1.192497988541921
    assert [row["empty"] for row in body["levels"]] == [False, True]
    assert body["levels"][1]["faces"] == 0


def test_stopped_and_malformed_status_never_invent_progress(tmp_path):
    reader = Reader(tmp_path)
    (tmp_path / "STATUS.json").write_text(
        json.dumps({"status": "CHECKPOINTED_STOP", "next_tile": 4, "total_tiles": 32})
    )
    stopped = mesh_progress.project(reader, run_with([-1.0]), attempt("EXITED"), now=100.0, sample_key=None)
    assert stopped["phase"] == "Stopped" and stopped["completed"] == 4 and stopped["eta_seconds"] is None

    (tmp_path / "STATUS.json").write_text(json.dumps({"status": "EXTRACTING", "next_tile": "9", "total_tiles": None}))
    broken = mesh_progress.project(reader, run_with([-1.0]), attempt(), now=100.0, sample_key=None)
    assert broken["completed"] is None and broken["total"] is None
