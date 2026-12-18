---
description: Reproduce a logic failure and verify the fix against the same case
agent: build
---
Failure: $ARGUMENTS

Follow AGENTS.md. Search Hindsight for the intended behavior and confirm it
in the current contract. Reproduce the failure on the original in isolation.
Record the input, revision, environment, expected result and actual result.
If reproduction fails, report the gap before changing behavior.

Add a failing regression test and a passing control. Apply the smallest fix.
Repeat both cases and run required checks. Preserve thresholds and fixtures.
Launch scientific-reviewer as a fresh subagent with the scoped diff, baseline,
paths and before/after evidence. Wait for its verdict. Resolve and recheck
findings. Mark missing independent review as pending.
