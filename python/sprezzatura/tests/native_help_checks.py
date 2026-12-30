"""Compare the published workflow options with the installed executable."""

import json
import re
import subprocess
import sys
from pathlib import Path


def check(binary: str) -> None:
    root = Path(__file__).resolve().parents[3]
    commands = json.loads((root / "apps/native/catalogue.json").read_text())["commands"]
    help_text = subprocess.check_output([binary, "--help"], text=True)
    for command in commands:
        args = command["command"]
        name = " ".join(args)
        if f"  sprezzatura {name}" not in help_text:
            raise ValueError(f"Missing command: {name}")
        detail = subprocess.check_output([binary, *args, "--help"], text=True)
        if name == "wfrows":
            actual = re.findall(r"^Optional --([a-z0-9-]+)", detail, re.MULTILINE)
            expected = command["prefix_options"]
            for action in command["subcommands"]:
                if not re.search(rf"(?<![a-z-]){action}(?![a-z-])", detail):
                    raise ValueError(f"Missing row solver action: {action}")
        else:
            actual = re.findall(r"^    --([a-z0-9-]+):", detail, re.MULTILINE)
            expected = command["options"]
        if sorted(actual) != sorted(expected):
            raise ValueError(f"Help differs for {name}: {actual} vs {sorted(expected)}")
    print(f"Verified executable help for {len(commands)} catalogue entries.")


if __name__ == "__main__":
    check(sys.argv[1])
