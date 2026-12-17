---
description: Run repository checks and report the evidence for each claim
agent: qualification
subagent: true
---
Scope: $ARGUMENTS (default: current changes).

Follow AGENTS.md and CONTRIBUTING.md. Inspect the diff and existing checks.
Use Python 3.12 and the documented isolated environments. Request these checks:

- make check-fast PYTHON=python3.12
- make verify-pilot PYTHON=python3.12
- make test-packages PYTHON=/absolute/venv/bin/python OUT=/new/external/path
- make qualify PLAN=1 PYTHON=python3.12
- make docs-check for documentation changes

Replace example paths with approved absolute paths. Return unavailable or
out-of-scope component checks to the parent. Preserve failures.
Report each command, status, evidence path and blocker. Distinguish local,
installed and hardware results. The plan cannot qualify a release.
Do not edit source files or run the release campaign.
