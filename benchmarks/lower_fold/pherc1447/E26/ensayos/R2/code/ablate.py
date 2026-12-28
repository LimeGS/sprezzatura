"""Additional diagnostic runs. Only change the stated parameters. Preserve the production runner."""

import sys
from pathlib import Path

from isolate import f, require, root, run

mode = sys.argv[1]
require(mode in ("unlock", "unrefined"), "mode")
path = root / (mode + "_runner.py")
text = Path(f.__file__).read_text()
if mode == "unlock":
    a = text.index('"sheet_lock": {')
    b = text.index('"turn_metric":', a)
    text = text[:a] + '"sheet_lock": False,\n        ' + text[b:]
    text = text.replace(
        'rec["sheet_lock"]["recto_edges"]["mode"] == "guarded"',
        'not rec["sheet_lock"]["enabled"]',
    )
else:
    text = text.replace('"tile_side": 1024', '"iterations": 0, "tile_side": 1024')
    text = text.replace(
        'and rec["pitch_um"] == PITCH',
        'and rec["pitch_um"] == PITCH and rec["turn_metric"]["blocks_changed"] == 0',
    )
require(not path.exists(), "existing runner")
path.write_text(text)
import importlib.util

spec = importlib.util.spec_from_file_location(mode + "_runner", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
import isolate

isolate.f = mod
run(mode, (169, 9, 5))
