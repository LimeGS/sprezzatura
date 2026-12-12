"""Field-continuation API check, executed by the CLI's own Python in the image.

Stdlib + ``winding_field`` only: it runs under the CLI interpreter, not Studio's.
No solver call: it checks the installed API, the saved identity and the budget.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args(argv)
    try:
        root = Path(args.run).absolute()
        saved = json.loads((root / "RUN.json").read_bytes())
        config = saved["config"]
        from winding_field import workflow
        from winding_field.field_budget import effective_budget

        if saved.get("implementation_sha256") != workflow.implementation_sha():
            raise ValueError("Scientific implementation differs from the saved run.")
        if not config.get("bounded_preparation") or Path(config["output"]).resolve() != root.resolve():
            raise ValueError("Continuation requires the original bounded output.")
        if "field_sweeps" not in inspect.signature(workflow.run).parameters:
            raise ValueError("Installed workflow has no field sweep continuation API.")
        print(json.dumps(dict(budget=effective_budget(root / "field", config.get("sweeps", 4)))))
        return 0
    except Exception as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
