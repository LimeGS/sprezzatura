"""Check the repository command templates without a running OpenCode server."""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / ".opencode"
RULES = (
    ('"*"', "*", "deny"),
    ("read", "*", "allow"),
    ("read", "**/.env*", "deny"),
    ("glob", "*", "allow"),
    ("grep", "*", "allow"),
    ("hindsight_search_pages", "*", "allow"),
    ("hindsight_list_pages", "*", "allow"),
    ("hindsight_read_page", "*", "allow"),
    ("shell", "git status --short", "allow"),
    ("shell", "git diff --no-ext-diff --no-textconv HEAD", "allow"),
)


def reviewer_policy(rules: tuple[tuple[str, str, str], ...]) -> str:
    return "mode: subagent\npermissions:\n" + "".join(
        f'  - action: {action}\n    resource: "{resource}"\n    effect: {effect}\n'
        for action, resource, effect in rules
    )


class OpenCodeTest(unittest.TestCase):
    def test_commands(self) -> None:
        for name, agent in {
            "context": "plan",
            "investigate": "architect",
            "experiment": "scientist",
            "commit-message": "architect",
            "implement": "build",
            "scientific-review": "scientific-reviewer",
            "regression": "build",
            "benchmark": "scientist",
            "verify-change": "qualification",
            "docs-audit": "qualification",
            "handoff": "build",
        }.items():
            with self.subTest(command=name):
                text = (ROOT / "commands" / f"{name}.md").read_text(encoding="utf-8")
                start, header, body = text.split("---\n", 2)
                self.assertEqual(start, "")
                self.assertIn(f"agent: {agent}", header.splitlines())
                self.assertIn("$ARGUMENTS", body)
                self.assertNotIn(
                    "!`", text, "Shell expansion bypasses tool permissions"
                )
                if name == "scientific-review":
                    self.assertIn("subagent: true", header.splitlines())
                if agent in {"scientist", "qualification", "architect"}:
                    self.assertIn("subagent: true", header.splitlines())
                if name in {"implement", "regression"}:
                    self.assertIn("scientific-reviewer", body)

    def test_specialist_permissions(self) -> None:
        agents = json.loads((ROOT / "opencode.json").read_text(encoding="utf-8"))[
            "agents"
        ]
        scopes = {
            "architect": [],
            "scientist": [],
            "qualification": [],
            "native-engineer": ["engine/src/*", "engine/tests/*", "apps/native/*"],
            "sdk-engineer": ["python/sprezzatura/*", "engine/include/wf/*.h"],
        }
        for name, paths in scopes.items():
            with self.subTest(agent=name):
                agent = agents[name]
                self.assertEqual(agent["mode"], "subagent")
                rules = [
                    (r["action"], r["resource"], r["effect"])
                    for r in agent["permissions"]
                ]
                expected = [
                    ("*", "*", "deny"),
                    ("read", "*", "allow"),
                    ("read", "*.env*", "deny"),
                    ("glob", "*", "allow"),
                    ("grep", "*", "allow"),
                    ("hindsight_list_pages", "*", "allow"),
                    ("hindsight_search_pages", "*", "allow"),
                    ("hindsight_read_page", "*", "allow"),
                ]
                git = ["git rev-parse HEAD", "git status --short"]
                if name == "architect":
                    git.reverse()
                if name in {"architect", "qualification"}:
                    git.append("git diff --no-ext-diff --no-textconv HEAD")
                if name == "architect":
                    git.append("git diff --cached --no-ext-diff --no-textconv")
                expected.extend(("shell", cmd, "allow") for cmd in git)
                expected.extend(("edit", path, "allow") for path in paths)
                approvals = {
                    "scientist": [
                        "python3.12 benchmarks/paired.py freeze *",
                        "python3.12 benchmarks/paired.py run *",
                        "python3.12 benchmarks/paired.py report *",
                        "python3.12 tools/repo/bench.py *",
                    ],
                    "qualification": [
                        "make check-fast PYTHON=python3.12",
                        "make verify-pilot PYTHON=python3.12",
                        "make test-packages PYTHON=*/bin/python OUT=/*",
                        "make qualify PLAN=1 PYTHON=python3.12",
                        "make docs-check",
                        "make docs-audit PYTHON=python3.12",
                    ],
                }
                if name in approvals:
                    expected.append(("external_directory", "*", "ask"))
                    expected.extend(("shell", cmd, "ask") for cmd in approvals[name])
                self.assertEqual(rules, expected)

    def test_record_templates(self) -> None:
        for command, template in {
            "experiment": "experiment",
            "benchmark": "experiment",
            "commit-message": "commit",
            "handoff": "handoff",
        }.items():
            path = f".opencode/templates/{template}.md"
            self.assertTrue((ROOT.parent / path).is_file())
            self.assertIn(path, (ROOT / f"commands/{command}.md").read_text())

    def test_independent_reviewer(self) -> None:
        text = (ROOT / "agents/scientific-reviewer.md").read_text(encoding="utf-8")
        _, header, _ = text.split("---\n", 2)
        description, policy = header.split("\n", 1)
        self.assertTrue(description.startswith("description: "))
        self.assertEqual(policy, reviewer_policy(RULES))
        for mutation in (
            RULES + (("edit", "*", "allow"),),
            RULES + (("subagent", "*", "allow"),),
            RULES + (("shell", "*", "allow"),),
            RULES[:-1],
            RULES[:-2] + RULES[-1:],
            RULES[1:] + RULES[:1],
        ):
            self.assertNotEqual(policy, reviewer_policy(mutation))

    def test_handoff(self) -> None:
        text = (ROOT / "commands/handoff.md").read_text(encoding="utf-8")
        self.assertIn("Missing, stale or INCOMPLETE review: report PENDING", text)
        self.assertIn("BLOCKED review: report BLOCKED", text)
        self.assertIn("Only a current PASS permits a successful review status", text)
