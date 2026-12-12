"""The verifier and its rules stay usable: tools/verify.py, REVIEW.md, approvals."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import verify  # noqa: E402

# Public options whose silent loss already happened once (3556a4b) or would break runs.
CRITICAL = [
    "run --nonconvergence-policy=continue",
    "run --reuse-from",
    "run --reuse-from-sha256",
    "run --flattening-method=slim",
    "run --flattening-method=default",
    "run --surface-output=native",
    "export-sheets --scope=sheet",
    "export-sheets --flattening-solver=slim",
    "resume",
    "prepared <action>=build",
    "prepared mesh --output",
]


def test_flag_inventory_sees_every_command_and_critical_option(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    done = subprocess.run(
        [sys.executable, str(ROOT / "tools/verify.py"), "--probe", "flags", "--work", tmp_path],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr
    inventory = set(json.loads(done.stdout.splitlines()[-1]))
    assert len(inventory) > 500
    assert not [entry for entry in CRITICAL if entry not in inventory]


def _check_review_paths(root, items):
    # A checkout has every path; the test image mounts a subset and also links /src.
    full_checkout = (root / ".git").exists()
    for item in items:
        pattern = item["pattern"].strip(" `")
        if pattern not in ("—", ""):
            re.compile(pattern)
        for glob in (p.strip(" `") for p in item["paths"].split(",")):
            if full_checkout or (root / glob.split("/")[0]).exists():
                assert any(root.glob(glob)) or (root / glob).exists(), (item["id"], glob)


def test_review_items_parse_with_valid_triggers():
    items = verify.review_items(ROOT / "REVIEW.md")
    ids = [item["id"] for item in items]
    assert ids == [f"R{i}" for i in range(1, len(ids) + 1)] and len(ids) >= 10
    for item in items:
        assert item["check"] and item["origin"]
    _check_review_paths(ROOT, items)


def test_review_paths_skip_unmounted_image_paths(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("")
    (tmp_path / "REVIEW.md").write_text(
        "| R1 | `src/*.py`, `.github/workflows/*` | — | path check | x |\n"
    )
    _check_review_paths(tmp_path, verify.review_items(tmp_path / "REVIEW.md"))


def test_review_step_matches_paths_and_changed_lines_only(tmp_path):
    (tmp_path / "REVIEW.md").write_text(
        "| R1 | `src/a.py` | — | path check | x |\n"
        "| R2 | `src/*.py` | `^-.*add_argument` | flag check | y |\n"
        "| R3 | `src/*.py` | `identity` | identity check | z |\n"
        "| R4 | `tests/*.py` | `add_argument` | other file check | w |\n"
    )
    diff = (
        "diff --git a/src/a.py b/src/a.py\n--- a/src/a.py\n+++ b/src/a.py\n"
        "-    p.add_argument('--gone')\n identity in context only\n"
        "diff --git a/docs/x.md b/docs/x.md\n+add_argument mentioned in prose\n"
    )
    step = verify.Step("review")
    verify.step_review(step, dict(base_tree=tmp_path, lines=verify.changed_lines(diff)))
    assert step.evidence["checklist"] == ["R1: path check", "R2: flag check"]


def test_approvals_are_explicit_and_reasoned():
    approved = json.loads((ROOT / "tools/verify-approved.json").read_text())
    assert set(approved) >= {"flags", "golden"}
    for section in ("flags", "golden"):
        assert all(isinstance(r, str) and len(r) > 10 for r in approved[section].values())


@pytest.mark.parametrize("name", sorted(verify.RUNNERS))
def test_every_step_is_documented_in_the_skill(name):
    skill = (ROOT / ".claude/skills/verify/SKILL.md").read_text()
    assert f"`{name}`" in skill


def test_flag_approvals_apply_only_to_observed_removals(monkeypatch, tmp_path):
    inventories = iter([["kept", "removed", "unapproved"], ["kept", "added"]])
    monkeypatch.setattr(verify, "run_probe", lambda *args: (next(inventories), None))
    step = verify.Step("flags")
    verify.step_flags(
        step,
        dict(
            base_tree=tmp_path, work=tmp_path, approved={"flags": {"removed": "x", "absent": "y"}}
        ),
    )
    assert step.evidence["approved_removals"] == ["removed"]
    assert step.evidence["removed"] == ["unapproved"]
    assert step.status == "FAIL"


def test_integrated_core_is_candidate_only(tmp_path, monkeypatch):
    current = tmp_path / "candidate"
    old = tmp_path / "old"
    source = tmp_path / "core/src"
    monkeypatch.setattr(verify, "REPO", current)
    monkeypatch.setattr(verify, "CANDIDATE_SRC", source)
    assert verify.science_paths(current) == [str(current / "src"), str(source)]
    assert verify.science_paths(old) == [str(old / "src")]
    monkeypatch.setattr(verify, "REFERENCE_SRC", tmp_path / "frozen")
    assert verify.science_paths(old) == [str(old / "src"), str(tmp_path / "frozen")]
    assert verify.science_paths(current) == [str(current / "src"), str(source)]
    with pytest.raises(ValueError, match="Git core tree"):
        verify.export_core("HEAD", tmp_path / "invalid")


def test_golden_memory_denial_never_counts_as_matching_output(monkeypatch, tmp_path):
    denial = {
        "matrix.lscm.sheet": {"message": "headroom unavailable", "report": {"admitted": False}}
    }
    probes = []

    def probe(name, tree, work):
        probes.append(name)
        return {"_resource_failures": denial, "field.solve.chunks": "a" * 64}, None

    monkeypatch.setattr(verify, "run_probe", probe)
    step = verify.Step("golden")
    verify.step_golden(step, dict(base_tree=tmp_path, work=tmp_path, approved={}))
    assert probes == ["golden", "golden"]
    assert step.status == "FAIL"
    assert "cgroup" in step.evidence["failures"][0]
    assert step.evidence["resource_failures"] == {"candidate": denial, "baseline": denial}
    assert step.evidence["identical"] == ["field.solve.chunks"]


@pytest.mark.parametrize(
    "candidate,verdict", [("a" * 64, "PASS"), ("b" * 64, "FAIL"), (None, "FAIL")]
)
def test_historical_verdict_is_independent(monkeypatch, tmp_path, candidate, verdict):
    name = "native.pipeline.slim.charts"

    def probe(key, tree, work):
        assert key == "historical_slim"
        if tree == tmp_path:
            return {name: "a" * 64}, None
        if candidate is None:
            return None, "no offline runtime"
        return {name: candidate}, None

    monkeypatch.setattr(verify, "run_probe", probe)
    step = verify.Step("historical-slim")
    verify.step_historical_slim(step, dict(base_tree=tmp_path, work=tmp_path))
    assert step.status == verdict


def test_native_probe_refuses_historical_override(monkeypatch):
    monkeypatch.setenv("WINDING_SLIM_BACKEND", "flatboi")
    recipe, reason = verify.slim_runtime()
    assert recipe is None
    assert "requires the resident CUDA SLIM backend" in reason
