"""The scientific SDK has no command-line parsing side effects."""

import json
from unittest.mock import patch

import pytest


@pytest.mark.parametrize(
    ("options", "flags"),
    [
        ({}, []),
        (
            dict(
                field_kernel="native",
                field_dtype="float32",
                prepared_cache_bytes=32768,
                field_chunk=24,
                roi=[1, 3, 2, 8, 1, 7],
                offline=True,
            ),
            [
                "--field-kernel",
                "native",
                "--field-dtype",
                "float32",
                "--prepared-cache-bytes",
                "32768",
                "--field-chunk",
                "24",
                "--roi",
                "1",
                "3",
                "2",
                "8",
                "1",
                "7",
                "--offline",
            ],
        ),
        (
            dict(field_coarse_factor=2, reserve_gib=0.5),
            ["--field-coarse-factor", "2", "--reserve-gib", "0.5"],
        ),
    ],
)
def test_run_config_parity(tmp_path, options, flags):
    from winding_field import cli
    from winding_field.run_config import resolve_run

    values = dict(
        source=str(tmp_path / "source"), output=str(tmp_path / "run"), device="cpu", **options
    )
    args = cli._parse_command(
        [
            "plan",
            "--source",
            values["source"],
            "--output",
            values["output"],
            "--device",
            "cpu",
            *flags,
        ]
    )
    with patch("winding_field.workflow.plan", side_effect=lambda config: config):
        expected, _, _ = cli._run(args)
    with patch("argparse.ArgumentParser", side_effect=AssertionError("SDK parsed argv")):
        actual = resolve_run(values)
    assert actual == expected
    assert json.loads(json.dumps(actual, allow_nan=False)) == actual


@pytest.mark.parametrize(
    "extra",
    [
        {"unknown_option": 1},
        {"field_chunk": True},
        {"field_kernel": "ghost"},
        {"roi": [0, 1]},
        {"offline": "false"},
        {"field_kernel": "native", "field_dtype": "float32", "preconditioner": "amg"},
        {"until": "field"},
        {"field_dtype": "float32"},
    ],
)
def test_run_request_rejects_invalid_options(extra):
    from winding_field.run_config import resolve_run

    with pytest.raises(ValueError):
        resolve_run(dict(source="dummy", output="unused", device="cpu", **extra))


def test_run_options_use_typed_local_devices(tmp_path):
    from winding_field.run_config import resolve_run

    options = dict(
        output=str(tmp_path),
        source="dummy",
        device="cpu",
        field_kernel="native",
        field_coarse_factor=2,
        field_colours=8,
        field_local_workers=2,
    )
    devices = ["cuda:0", "cuda:1"]
    for value in (devices, "cuda:0,cuda:1"):
        assert (
            resolve_run(dict(options, field_local_devices=value))["field_local_devices"] == devices
        )
    for change in (
        {"field_local_devices": 1},
        {"reserve_gib": None},
        {"field_local_devices": [None]},
    ):
        with pytest.raises(ValueError):
            resolve_run(dict(options, **change))


def test_reject_stage_before_any_source_resolution(tmp_path):
    from winding_field import cli

    with patch.object(
        cli, "resolve_source", side_effect=AssertionError("unexpected catalog request")
    ):
        assert (
            cli.main(
                [
                    "run",
                    "--device",
                    "cpu",
                    "--scroll",
                    "dummy",
                    "--output",
                    str(tmp_path / "run"),
                    "--surface-output",
                    "atlas",
                    "--until",
                    "original",
                ]
            )
            == 1
        )
    assert not (tmp_path / "run").exists()
