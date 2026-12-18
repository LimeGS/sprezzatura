"""Exercise the real Studio receipt consumer without starting a service."""

import json
import sys
from pathlib import Path


def main(output, log, config, binary):
    packages = Path(__file__).resolve().parents[2] / "packages"
    sys.path[:0] = [str(packages / name) for name in ("adapters", "contracts")]
    from studio_adapters.native import observe

    # No image, docker or GPU claim. The supplied digest binds the actual CLI.
    identity = {
        "image_id": "sha256:" + "a" * 64,
        "revision": "b" * 40,
        "variant": "cuda",
        "platform": "linux/amd64",
        "sdk": {"sha256": "c" * 64},
        "native_verifier_sha256": "d" * 64,
        "sdk_inventory_sha256": "e" * 64,
        "native": {
            "status": "PASS",
            "revision": "b" * 40,
            "binary_sha256": binary,
            "sdk_sha256": "c" * 64,
        },
    }
    result = observe(Path(output), Path(log), Path(config), identity, 0)
    print(json.dumps({"state": result.execution_state, "error": result.reason}))


if __name__ == "__main__":
    main(*sys.argv[1:])
