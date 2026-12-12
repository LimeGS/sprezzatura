"""Flags the CLI pairs with an explicit override on one dest keep both spellings."""

from __future__ import annotations

from studio_adapters.registry import get_adapter, registry
from studio_contracts.freeze import parameters_from_parser


def test_true_and_false_both_reach_argv():
    adapter = get_adapter("wf.run")
    argv = adapter.compile({"output": "/o", "source": "s", "bounded_preparation": True, "offline": True}, "n").argv
    assert "--bounded-preparation" in argv and "--offline" in argv
    argv = adapter.compile({"output": "/o", "source": "s", "offline": False}, "n").argv
    assert "--no-offline" in argv and "--offline" not in argv


def test_a_default_true_flag_still_turns_off():
    adapter = get_adapter("wf.scroll_plan")
    spec = adapter.contract["parameters"]["split_fibres"]
    assert spec["bool_flags"] == {"true": "--split-fibres", "false": "--no-split-fibres"}


def test_every_store_true_flag_of_the_contract_is_reachable():
    lost = []
    for adapter in registry().adapters():
        for name, spec in adapter.contract["parameters"].items():
            if (
                spec.get("action") == "storefalse"
                and not spec.get("bool_flags")
                and spec.get("help", "").startswith("explicit false override")
            ):
                lost.append(f"{adapter.operation_id}.{name}")
    assert lost == []


def test_value_flag_wins_over_its_unset_override():
    parser = {
        "options": [
            {"dest": "native_cpus", "option_strings": ["--auto-native-cpus"], "action": "storeconst", "const": None},
            {"dest": "native_cpus", "option_strings": ["--native-cpus"], "action": "store", "type": "int"},
        ]
    }
    spec = parameters_from_parser(parser)["native_cpus"]
    assert spec["flag"] == "--native-cpus" and spec["action"] == "store"
    assert spec["const_flag"] == {"flag": "--auto-native-cpus", "const": None}
