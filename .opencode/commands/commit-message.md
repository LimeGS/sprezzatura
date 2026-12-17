---
description: Draft a commit message from the staged diff without changing Git
agent: architect
subagent: true
---
Context: $ARGUMENTS

Check Hindsight for the relevant rationale. Inspect git status --short and
git diff --cached --no-ext-diff --no-textconv. If the index has no changes,
report EMPTY and stop. Flag mixed scopes, sensitive data and unrelated files
before drafting. For unsafe or ambiguous scope report BLOCKED and stop.
Use .opencode/templates/commit.md. Cover only staged changes, including
partial files. Verify claims against the staged diff. Mark missing validation
PENDING. Omit unsupported alternatives. Never stage, commit, amend or push.
