"""The checked-in browser client must match the live OpenAPI document."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_generated_client_is_current():
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "generate_client.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr + result.stdout
