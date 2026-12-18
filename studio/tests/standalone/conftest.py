"""Resolve studio.tools when pytest runs from the Studio directory."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
