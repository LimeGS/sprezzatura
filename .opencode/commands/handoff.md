---
description: Record verified results, outstanding reviews and the next reproducible step
agent: build
---
Scope: $ARGUMENTS (default: the current task).

Follow AGENTS.md. Fill .opencode/templates/handoff.md. Inspect the final diff
and check evidence for this revision. Separate staged and unstaged changes.
Check Hindsight for the initiative. Update the same page only for a material
plan change. Record verified corrections with evidence. Never assume session
retention. If memory is unavailable, report the gap and keep the local record.
Verify the independent review covers the final changes. Apply these rules:

- Missing, stale or INCOMPLETE review: report PENDING.
- BLOCKED review: report BLOCKED and list unresolved findings.
- PASS for the final diff: report the reviewed scope and remaining checks.

Only a current PASS permits a successful review status. Keep missing checks
pending even on PASS. Update docs/migration/STATUS.md
and records/state.json only for this task. Preserve unrelated entries.
Report decisions, affected contracts, commands, outcomes, residual risks and
the next reproducible step. Keep private inputs and credentials out of records.
Recheck the final scope after updating records. Mark changed review scope
PENDING. Suggest /commit-message only for staged work. Do not commit or publish.
