"""Sample the first version lookup before loading the installed wheel checks."""

import resource
import sys
import time
from importlib import metadata

if sys.argv[1] == "--clock":
    # Share the probe's monotonic time base without starting Python inside each interval.
    for _ in sys.stdin:
        print(time.monotonic_ns(), flush=True)
    sys.exit()

version = metadata.version(sys.argv[1])
ready = time.monotonic_ns()
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

import json
import runpy
from pathlib import Path

checks = runpy.run_path(str(Path(__file__).with_name("installed_identity.py")))
receipt = checks["installed"](version)
receipt["metadata_ready_ns"] = ready
receipt["metadata_peak_rss_bytes"] = rss if sys.platform == "darwin" else rss * 1024
print(json.dumps(receipt))
