"""Keep the pinned wf docker-install entry point on the reviewed image builder."""

from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    run_path(
        str(Path(__file__).resolve().parent / "packaging/build_image.py"),
        run_name="__main__",
    )
