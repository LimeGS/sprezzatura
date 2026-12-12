"""Field-solver rules mirror the CLI config's refusals (CLI 2.0.0, 3754afa)."""

from __future__ import annotations

import pytest
from studio_adapters.field_rules import field_rule_issues, local_devices

PRIOR = {"field_prior": "/data/workspaces/run/cli-output", "field_orientation": "prior-gradient"}


def codes(parameters, operation="wf.run"):
    return [issue.code for issue in field_rule_issues(operation, parameters)]


def test_only_field_operations_are_checked():
    assert codes({"field_colours": 8}, "wf.export_sheets") == []


@pytest.mark.parametrize(
    "parameters",
    [
        {},
        {"field_coarse_factor": 8, "field_colours": 8, "field_local_workers": 64},
        {**PRIOR, "field_orientation_max_disagreement": 0.5, "field_orientation_min_probes": 16},
        {**PRIOR, "field_orientation_max_disagreement": 1},
        {"field_prior": "/p", "field_scope": "supported"},
        {"disk_estimate_fraction": 0.35},
        {"disk_estimate_fraction": 1},
    ],
)
def test_accepted(parameters):
    assert codes(parameters) == []


@pytest.mark.parametrize(
    "parameters,code",
    [
        ({**PRIOR, "field_orientation_min_probes": 4}, "FIELD_ORIENTATION_CHECK"),
        (
            {**PRIOR, "field_orientation_max_disagreement": 1, "field_orientation_min_probes": 4},
            "FIELD_ORIENTATION_CHECK",
        ),
        (
            {**PRIOR, "field_orientation_max_disagreement": 0.5, "field_orientation_min_probes": 17},
            "FIELD_ORIENTATION_CHECK",
        ),
        ({**PRIOR, "field_orientation_max_disagreement": 1.5}, "FIELD_ORIENTATION_CHECK"),
        ({"field_prior_calibration": "inherit"}, "FIELD_PRIOR_REQUIRED"),
        ({"field_coarse_factor": 8, "field_colours": 8, "field_advice": True}, "FIELD_COLOURS_NEEDS_RAM"),
        ({"field_coarse_factor": 8, "field_colours": 8, "bounded_preparation": True}, "FIELD_COLOURS_NEEDS_RAM"),
        ({"field_coarse_factor": 8, "field_colours": 8, "field_local_devices": " , "}, "FIELD_LOCAL_DEVICES"),
        ({"field_coarse_factor": 8, "field_colours": 4}, "FIELD_COLOURS"),
        ({"disk_estimate_fraction": 0}, "DISK_ESTIMATE_FRACTION"),
        ({"disk_estimate_fraction": 1.5}, "DISK_ESTIMATE_FRACTION"),
    ],
)
def test_refused(parameters, code):
    assert code in codes(parameters)


def test_local_devices_parse_like_the_cli():
    assert local_devices("cuda:0, cuda:1,") == ["cuda:0", "cuda:1"]
    assert local_devices(["cpu"]) == ["cpu"]
