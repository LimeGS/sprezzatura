"""Check installed modules, kernels and resources against the staged wheel payloads."""

import hashlib
from importlib import metadata
import importlib.util
import json
from pathlib import Path
import sys


def verify(receipt):
    for name, module in (("core", "field_runtime"), ("cli", "winding_field")):
        record = receipt[name]
        distribution = metadata.distribution(record["distribution"])
        if distribution.version != record["version"]:
            raise ValueError(f"unexpected {name} version")
        location = Path(distribution.locate_file("")).resolve()
        if not location.is_relative_to(Path(sys.prefix).resolve()):
            raise ValueError(f"{name} located outside installed environment")
        spec = importlib.util.find_spec(module)
        expected = "field_runtime.py" if name == "core" else "winding_field/__init__.py"
        if not spec or not spec.origin or Path(spec.origin).resolve() != location / expected:
            raise ValueError(f"unexpected {name} import origin")
        if expected not in record["files"]:
            raise ValueError(f"missing {name} entry module")
        data_prefix = record["wheel"].removesuffix("-py3-none-any.whl") + ".data/data/"
        for member, digest in record["files"].items():
            if member.startswith(data_prefix):
                path = Path(sys.prefix) / member.removeprefix(data_prefix)
            else:
                path = location / member
            if not path.resolve().is_relative_to(Path(sys.prefix).resolve()):
                raise ValueError(f"unexpected wheel path {member}")
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"installed {name} member differs: {member}")


if __name__ == "__main__":
    receipt = json.loads(Path(sys.argv[1]).read_bytes())
    verify(receipt)
    print(json.dumps(receipt, sort_keys=True))
