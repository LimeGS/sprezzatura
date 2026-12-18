"""Expose the C++ tests and pinned comparison to root unittest discovery."""

import os
import subprocess
import sys
import unittest
from pathlib import Path


class TestOracle(unittest.TestCase):
    def test_standalone_oracles(self):
        root = Path(__file__).resolve().parents[2]
        subprocess.run(
            ["bash", "tools/oracles/run.sh", "oracle_test"], cwd=root, check=True
        )
        subprocess.run(
            [
                "bash",
                "tools/oracles/replay_test.sh",
                "build/oracles/oracle",
                "build/oracles/oracle_test",
            ],
            cwd=root,
            env=dict(os.environ, ORACLE_PYTHON=sys.executable),
            check=True,
        )
