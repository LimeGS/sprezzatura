"""Keep both identity checks in the pinned Colab notebook on the same verifier."""

from pathlib import Path
from runpy import run_path

_VERIFIER = Path(__file__).resolve().parent / "qualification/installed_identity.py"
if __name__ == "__main__":
    run_path(str(_VERIFIER), run_name="__main__")
else:
    main = run_path(str(_VERIFIER))["main"]
