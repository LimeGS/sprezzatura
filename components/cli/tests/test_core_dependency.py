from pathlib import Path

import numpy as np
import pytest


def test_cli_uses_the_installed_numerical_library():
    import block_solver
    import field_observations
    from winding_field import field, meshes, predict, surface_mesh
    from winding_field.flattening import legacy_charts as flatten

    assert field.solve_blocks is block_solver.solve_blocks
    assert predict.density_normals is field_observations.density_normals
    assert meshes.extract_mesh is surface_mesh.extract_mesh
    assert flatten.MeshReader is surface_mesh.MeshReader


def test_changed_external_solver_rejects_resume_without_rewriting_products(tmp_path, monkeypatch):
    import field_solver
    from ct_fixture import write_ct
    from winding_field import workflow

    source = write_ct(tmp_path / "ct.zarr", np.full((8, 8, 16), 200, np.uint8))
    output = tmp_path / "run"
    config = dict(
        source=str(source),
        output=str(output),
        prediction="classical",
        cache=str(tmp_path / "cache"),
        reserve_bytes=0,
    )
    state = workflow.run(config, until="prepare")
    # A run from before stage compatibility records (compat.py) keeps the exact-implementation
    # rule; runs with a record refuse a changed core by its major version (test_run_compat.py).
    from winding_field.util import atomic_json

    del state["compat"]
    atomic_json(output / "RUN.json", state)
    before = {name: (output / name).read_bytes() for name in ("RUN.json", "PREPARED.json")}
    original = workflow.file_sha
    solver = Path(field_solver.__file__).resolve()
    monkeypatch.setattr(
        workflow,
        "file_sha",
        lambda path: "0" * 64 if Path(path).resolve() == solver else original(path),
    )
    with pytest.raises(ValueError, match="implementation changed"):
        workflow.run(state["config"], resume=True, until="prepare")
    assert all((output / name).read_bytes() == contents for name, contents in before.items())


def test_prepared_command_reports_input_errors_without_creating_output(tmp_path, capsys):
    from winding_field.cli import main

    output = tmp_path / "field"
    assert (
        main(
            [
                "prepared",
                "build",
                "--config",
                str(tmp_path / "missing.json"),
                "--output",
                str(output),
            ]
        )
        == 2
    )
    assert "configuration/input error" in capsys.readouterr().err
    assert not output.exists()


def test_public_core_checkpoint_and_profiler_contracts(tmp_path):
    import block_solver
    import field_store

    path = tmp_path / "manifest.json"
    path.write_bytes(field_store.json_bytes({"b": 2, "a": 1}))
    raw = field_store.read_file(path, expected_bytes=13)
    assert raw == b'{"a":1,"b":2}'
    assert field_store.json_load(raw) == {"a": 1, "b": 2}
    with pytest.raises(ValueError, match="duplicate"):
        field_store.json_load(b'{"a":1,"a":2}')
    with pytest.raises(ValueError, match="size"):
        field_store.read_file(path, expected_bytes=12)
    phases = {
        label
        for owner, attr, label in block_solver.solver_profile_sites()
        if callable(getattr(owner, attr))
    }
    assert phases == {"input_validation_transfer", "reductions", "output_transfer"}
