---
description: Implement an agreed change with acceptance checks and independent review
agent: build
---
Change: $ARGUMENTS

Follow AGENTS.md. Check Hindsight decisions against the applicable contracts
and inspect existing changes. Preserve unrelated work. For a new initiative,
record the agreed plan before editing. Define success and regression cases.
For delegated tasks, assign native-engineer to C++ implementation and tests,
sdk-engineer to C headers and Python bindings, and architect to interface
analysis. Give each writer explicit paths, base and acceptance cases. Keep
parallel writers in separate worktrees. The parent integrates cross-boundary
changes and requests checks from qualification.
Implement the scoped change with tests and documentation. Run the required
checks and report failures and missing evidence.

Before handoff, launch scientific-reviewer as a fresh subagent with the base,
changed paths, scoped diff, contracts and test evidence. For sensitive inputs,
provide safe references only. Wait for the report. Resolve findings and submit
changed work for fresh review. If review is unavailable, report it as pending.
