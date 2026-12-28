"""Compare scientific payload and check archive links after a fresh repeat."""

import hashlib
import json
import re
import sys
from pathlib import Path


def verify(first: Path, second: Path):
    def normalized(path):
        doc = json.loads(path.read_text())
        for key in ("90", "91"):
            if key in doc:
                doc[key].pop("time_s", None)
        doc.pop("wall_s", None)
        return doc

    for file in sorted(first.glob("*.json")):
        if normalized(file) != normalized(second / file.name):
            raise ValueError(file)
        print(file.name, "science fields identical")
    for file in sorted(first.glob("*.npz")):
        if file.read_bytes() != (second / file.name).read_bytes():
            raise ValueError(file)
        print(file.name, hashlib.sha256(file.read_bytes()).hexdigest())
    for file in sorted(first.glob("*.md")):
        for target in re.findall(r"\]\(([^)]+)\)", file.read_text()):
            if not (first / target).is_file():
                raise FileNotFoundError(target)
    print("links OK")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent, Path(sys.argv[1]))
