import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/sprezzatura/src"))

from sprezzatura import commands, workflow


class GeneratedCommands(unittest.TestCase):
    def test_module_matches_the_catalogue(self):
        # SDK-104: the typed wrappers are generated from apps/native/catalogue.json.
        result = subprocess.run(
            [sys.executable, "tools/sdk/generate_commands.py", "--check"],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout)
        catalogue = json.loads((ROOT / "apps/native/catalogue.json").read_text())
        names = {
            "_".join(e["command"]).replace("-", "_") for e in catalogue["commands"]
        }
        self.assertEqual(names, set(commands.__all__))

    def test_options_become_command_words(self):
        seen = []
        with patch.object(
            workflow, "run_words", lambda words, check: seen.append(words)
        ):
            commands.scroll_solve(
                config="s.json", output="out", sweeps=10, keep_sweeps=2
            )
            commands.monitor(log="e.jsonl", once=True)
            commands.fetch_zarr(config="m.json", output="cache")
            commands.fibres(
                config="f.json",
                provider="/p",
                checkpoint="c",
                device=["cuda:0", "cuda:1"],
                output="o",
            )
            commands.wfrows("--help")
        self.assertEqual(
            seen,
            [
                [
                    "scroll",
                    "solve",
                    "--config",
                    "s.json",
                    "--output",
                    "out",
                    "--sweeps",
                    "10",
                    "--keep-sweeps",
                    "2",
                ],
                ["monitor", "--log", "e.jsonl", "--once"],
                ["fetch-zarr", "--config", "m.json", "--output", "cache"],
                [
                    "fibres",
                    "--config",
                    "f.json",
                    "--provider",
                    "/p",
                    "--checkpoint",
                    "c",
                    "--device",
                    "cuda:0,cuda:1",
                    "--output",
                    "o",
                ],
                ["wfrows", "--help"],
            ],
        )

    def test_sweep_verification_reuses_the_original_mapping(self):
        seen = []
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(
                workflow, "run_words", lambda words, check: seen.append(words)
            ),
        ):
            config = {"schema": "sprezzatura-native-v1", "observations": {}}
            with self.assertRaises(workflow.EngineError):
                commands.scroll_verify(config=config, config_dir=folder, output="out")
            self.assertEqual(list(Path(folder).iterdir()), [])
            commands.scroll_solve(config=config, config_dir=folder, output="out")
            commands.scroll_verify(config=config, config_dir=folder, output="out")
            self.assertEqual(seen[1], ["scroll", "verify", *seen[0][2:]])
            self.assertEqual(len(list(Path(folder).iterdir())), 1)
            commands.scroll_verify(output="tiles", chunk=16)
            self.assertEqual(
                seen[2], ["scroll", "verify", "--output", "tiles", "--chunk", "16"]
            )

    def test_mapping_configuration_is_content_addressed(self):
        seen = []
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(
                workflow, "run_words", lambda words, check: seen.append(words)
            ),
        ):
            config = {"schema": "sprezzatura-native-v1", "ct": "ct.npy"}
            commands.plan(config=config, config_dir=folder)
            commands.plan(config=dict(reversed(config.items())), config_dir=folder)
            files = list(Path(folder).iterdir())
            self.assertEqual(len(files), 1)
            self.assertEqual(json.loads(files[0].read_text()), config)
            self.assertEqual(seen[0], seen[1])
            self.assertEqual(seen[0], ["plan", "--config", str(files[0])])
            files[0].write_text("{}\n")
            with self.assertRaises(workflow.EngineError):
                commands.plan(config=config, config_dir=folder)
        with self.assertRaises(TypeError):
            workflow.run("monitor", log="x", once="yes")
        with self.assertRaises(TypeError):
            workflow.run("verify", output="x", chunk=True)


if __name__ == "__main__":
    unittest.main()
