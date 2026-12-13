"""Run the Studio API, dispatch and observations against a simulated locked image."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from studio_adapters import native
from studio_adapters.base import Capabilities
from studio_adapters.registry import get_adapter
from studio_api.services import capabilities, plans, runs
from studio_contracts.digests import file_sha256
from studio_contracts.snapshot import load_contract
from studio_worker import launcher
from test_run_lifecycle import claim


@pytest.fixture
def identity(monkeypatch):
    identity = dict(
        image_id="sha256:" + "a" * 64,
        image="example:v1",
        revision="b" * 40,
        variant="cuda",
        platform="linux/amd64",
        sdk={"sha256": "c" * 64},
        native_verifier_sha256="d" * 64,
        sdk_inventory_sha256="e" * 64,
        native=dict(status="PASS", revision="b" * 40, binary_sha256="f" * 64, sdk_sha256="c" * 64),
    )
    monkeypatch.setitem(load_contract().data, "runtime_identity", identity)
    monkeypatch.setattr(
        capabilities,
        "runtime",
        lambda: {
            "cli_executable": "winding-field",
            "python_executable": "python",
            "runtime_identity": identity,
            "image": identity["image"],
        },
    )
    # Model the additive candidate flags on the archived B parser. Do not edit its files.
    for name in ("build", "resume"):
        adapter = get_adapter(f"wf.prepared_{name}")
        monkeypatch.setattr(adapter, "runtime_identity", identity)
        options = {k: dict(dest=k, value_kind="int", flag="--" + k.replace("_", "-")) for k in native.OPTIONS}
        options["engine"] = dict(dest="engine", choices=["native", "python"], flag="--engine")
        options["native_spill_rows"]["value_kind"] = "bool"
        monkeypatch.setattr(
            adapter,
            "contract",
            {
                **adapter.contract,
                "parameters": {**options, **adapter.contract["parameters"]},
                "options": list(dict.fromkeys([*adapter.contract["options"], *options])),
            },
        )
    return identity


@pytest.mark.parametrize(
    "change",
    [
        {"native_workers": 2},
        {"native_iterations": True},
        {"native_iterations": -1},
        {"native_iterations": 1_000_001},
        {"native_block_size": 65_537},
        {"native_spill_rows": 1},
        {"native_spill_rows": True, "native_block_size": 16_777_217},
        {"native_coarse_factor": 2},
        {"prefetch": True},
        {"engine": "python"},
        {"device": "cpu"},
    ],
)
def test_native_invalid(identity, change):
    adapter = get_adapter("wf.prepared_build")
    parameters = dict(config="field.json", output="$OUTPUT", engine="native", native_iterations=2)
    parameters.update(change)
    assert not adapter.preflight(parameters, Capabilities("python", "winding-field", False)).ok
    with pytest.raises(ValueError):
        adapter.compile(parameters, "preview")


def test_larger_partition_requires_explicit_spill(identity):
    adapter = get_adapter("wf.prepared_build")
    request = dict(
        config="field.json", engine="native", native_iterations=1, native_block_size=1_048_576, native_spill_rows=True
    )
    assert native.native_issue(adapter, request) is None


def test_default_spill_flag_keeps_python_available():
    adapter = get_adapter("wf.prepared_build")
    request = {"engine": "python", "native_spill_rows": False}
    assert native.native_issue(adapter, request) is None
    request["native_spill_rows"] = True
    assert native.native_issue(adapter, request)


def test_registered_native_build_and_resume(client, headers, project_id, tmp_path, identity, monkeypatch):
    arrays = {k: tmp_path / f"{k}.npy" for k in ("target", "weights", "observed")}
    for p in arrays.values():
        p.write_bytes(b"test data")
    config = tmp_path / "field.json"
    config.write_text(
        json.dumps(
            dict(
                schema="winding-field-run-v1",
                grid={"shape_zyx": [1, 1, 16]},
                observations={k: dict(path="/untrusted", sha256=file_sha256(p)) for k, p in arrays.items()},
            )
        )
    )
    inputs = {**arrays, "config": config}

    def resolve(session, project_id, requested):
        return {k: {"path": str(inputs[k]), "bytes": 1, "kind": "file", "revision_id": k} for k in requested}

    monkeypatch.setattr(plans, "resolve_inputs", resolve)
    r = client.post(
        "/v1/workers/register",
        json=dict(
            name="native",
            token="test-worker-token",
            capabilities=dict(runtime_identity=identity, cli_image=identity["image"]),
        ),
    )
    assert r.status_code == 201, r.text
    worker = {"X-Worker-Token": r.json()["token"]}
    url = f"/v1/projects/{project_id}"
    parameters = dict(
        engine="native", native_iterations=1, native_block_size=8, native_workers=2, native_spill_rows=True
    )
    body = {"recipe_id": "prepared.build.npy", "parameters": parameters, "input_revisions": {k: k for k in inputs}}
    rejected = client.post(url + "/plans", headers=headers, json={**body, "input_revisions": {"config": "config"}})
    assert rejected.status_code == 422
    r = client.post(url + "/runs", headers=headers, json={**body, "name": "native"})
    assert r.status_code == 202, r.text
    run = r.json()
    assignment = claim(client, worker)
    assert assignment["argv"][:3] == ["winding-field", "prepared", "build"]
    assert "--device" not in assignment["argv"]
    config = Path(assignment["workspace"]) / "surface-run.json"
    assert "/untrusted" not in config.read_text()
    env = {**assignment["env"], "STUDIO_WORKER_CONTAINER_IMAGE": identity["image"]}
    output = Path(assignment["output_path"])
    monkeypatch.setattr(launcher, "_docker", lambda *a: SimpleNamespace(stdout=identity["image_id"], returncode=0))
    args = launcher.containerize(assignment["argv"], env, config.parent, output_path=str(output))
    assert "/studio-prepared/target.npy:ro" in " ".join(args)
    assert f"{output}:{output}" not in args and args[args.index("--network") + 1] == "none"
    with pytest.raises(launcher.RuntimeImageRequired):
        launcher.containerize(
            assignment["argv"],
            {**env, "STUDIO_EXPECTED_CLI_ID": "sha256:" + "0" * 64},
            config.parent,
            output_path=str(output),
        )
    output.mkdir()
    (output / "state").mkdir()
    checkpoint = b"prepared generation"
    generation = hashlib.sha256(checkpoint).hexdigest()
    saved = output / "state" / generation
    saved.write_bytes(checkpoint)
    (output / "state/CURRENT").write_text(generation)
    plan = dict(
        backend="cpu",
        precision="float64",
        method="multiplicative-schwarz",
        nodes=16,
        rows=15,
        blocks=2,
        block_size=8,
        coarse_factor=None,
        problem_sha256="a" * 64,
        rtol=1e-12,
    )
    bound = dict(
        binary_sha256="f" * 64,
        config_sha256=file_sha256(config),
        implementation_sha256={"sprezzatura.prepared": "a" * 64},
        plan=plan,
    )
    (output / "native-source.json").write_text(json.dumps(bound))
    receipt = dict(
        **bound,
        generation_sha256=generation,
        physical_review="unassessed",
        converged=False,
        reason="maxiter",
        **plan,
        energy=1,
        residual_norm=2,
        relative_residual=2,
        iterations=1,
        verification=dict(
            status="NONCONVERGED",
            global_converged=False,
            residual_l2=2,
            rhs_l2=1,
            rtol=1e-5,
            fixed_storage_max_error=0,
            physical_acceptance=False,
        ),
    )
    # The receipt must agree with the actual recipe, even if its inner and
    # outer plan copies are changed together.
    for changes in ({"nodes": 15}, {"rows": 14}, {"rows": 67_108_865}):
        changed = dict(receipt, plan=plan | changes, **changes)
        assert not native._valid_metrics(changed, config)
    log = Path(assignment["logs_path"]) / "stdout.log"
    log.parent.mkdir(exist_ok=True)
    log.write_text(json.dumps(receipt))
    completed = client.post(
        f"/v1/workers/attempts/{assignment['attempt_id']}/complete",
        headers=worker,
        json=dict(exit_code=0, killed=False, process_identity={"pid": 1}),
    )
    assert completed.status_code == 200, completed.text
    current = client.get(url + "/runs/" + run["id"], headers=headers).json()
    assert current["state"] == "PAUSED", current
    model = SimpleNamespace(operation_id="wf.prepared_build", frozen_request=run["frozen_request"])
    resumed = runs.resume_parameters(model)
    assert resumed["native_workers"] == 2 and resumed["native_spill_rows"] is True
    assert runs.resume_parameter_overrides(model, {"parameters": {"native_iterations": 4}}) == {"native_iterations": 4}
    action_url = url + "/runs/" + run["id"] + "/actions"

    def resume(limit):
        return client.post(
            action_url,
            headers=headers,
            json={
                "action": "resume",
                "expected_revision": current["revision"],
                "payload": {"parameters": {"native_iterations": limit}},
            },
        )

    assert resume(0).status_code == 422
    response = resume(4)
    assert response.is_success, response.text
    assignment = claim(client, worker)
    argv = assignment["argv"]
    assert argv[:3] == ["winding-field", "prepared", "resume"]
    assert argv[argv.index("--native-iterations") + 1] == "4" and "--native-spill-rows" in argv
    assert assignment["output_path"] == str(output)
    # The receipt must agree with the actual recipe, even if its inner and
    # outer plan copies are changed together.
    for changes in ({"nodes": 15}, {"rows": 14}, {"rows": 67_108_865}):
        changed = dict(receipt, plan=plan | changes, **changes)
        assert not native._valid_metrics(changed, config)
    log = Path(assignment["logs_path"]) / "stdout.log"
    log.parent.mkdir(exist_ok=True)
    receipt.update(
        converged=True,
        reason="converged",
        residual_norm=0,
        relative_residual=0,
        verification=dict(
            status="VERIFIED",
            global_converged=True,
            residual_l2=0,
            rhs_l2=1,
            rtol=1e-5,
            fixed_storage_max_error=0,
            physical_acceptance=False,
        ),
    )
    field = {}
    for suffix, entry in ((".npy", field), (".mask.npy", field.setdefault("mask", {}))):
        path = output / (generation + suffix)
        path.write_bytes(b"array")
        entry.update(path=str(path), sha256=file_sha256(path))
    log.write_text(json.dumps(dict(receipt, field=field)))
    observed = native.observe(output, log, config, identity, 0)
    assert observed.numerical_state == "VERIFIED" and len(observed.publications) == 2
    completed = client.post(
        f"/v1/workers/attempts/{assignment['attempt_id']}/complete",
        headers=worker,
        json=dict(exit_code=0, killed=False, process_identity={"pid": 2}),
    )
    assert completed.status_code == 200, completed.text
    final = client.get(url + "/runs/" + run["id"], headers=headers).json()
    assert final["state"] == "COMPLETED" and final["numerical_state"] == "VERIFIED"
    saved.unlink()
    assert native.observe(output, log, config, identity, 0).execution_state == "FAILED"
    saved.write_bytes(b"changed")
    assert native.observe(output, log, config, identity, 0).execution_state == "FAILED"
    saved.write_bytes(checkpoint)
    for change in (
        {"residual_l2": 1},
        {"residual_l2": True},
        {"status": "NONCONVERGED"},
        {"physical_acceptance": True},
        {"fixed_storage_max_error": 1},
    ):
        log.write_text(json.dumps(dict(receipt, field=field, verification={**receipt["verification"], **change})))
        assert native.observe(output, log, config, identity, 0).execution_state == "FAILED"
    log.write_text(json.dumps(dict(receipt, field=field)))
    path.write_bytes(b"corrupt")
    assert native.observe(output, log, config, identity, 0).execution_state == "FAILED"


@pytest.mark.parametrize(
    "extra", ['"schema":"invalid"', '"v":NaN', '"v":Infinity', '"v":1e400', '"v":' + "[" * 128 + "]" * 128]
)
def test_reject_ambiguous_recipe_before_rebinding(tmp_path, extra):
    config = tmp_path / "config.json"
    array = tmp_path / "input.npy"
    array.write_bytes(b"data")
    observations = {
        key: {"path": array.name, "sha256": file_sha256(array)} for key in ("target", "weights", "observed")
    }
    valid = json.dumps({"schema": "winding-field-run-v1", "observations": observations})
    config.write_text("{" + extra + "," + valid[1:])
    resolved = {key: {"path": str(array)} for key in observations}
    with pytest.raises(ValueError, match="JSON"):
        native.bind_config({"config": {"path": str(config)}, **resolved})
