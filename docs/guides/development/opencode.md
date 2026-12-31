# OpenCode and Hindsight

Open the repository root. Read [AGENTS.md](../../../AGENTS.md) and the
[contribution guide](../../../CONTRIBUTING.md). The project
[configuration](../../../.opencode/opencode.json) defines specialist permissions.
Use a separate branch, worktree and data directory for each concurrent writer.

## Follow one change

1. Run [/context](../../../.opencode/commands/context.md) with a topic such
   as `CLI-047`. Examine the Hindsight bank and coverage, then compare a claim
   with the current contract and code. Report unavailable sources. Do not
   assume that a synchronized bank contains transcripts or complete diffs.
2. Use [/investigate](../../../.opencode/commands/investigate.md) for a
   read-only analysis by `architect`. Give the base, paths and expected result.
3. Use [/regression](../../../.opencode/commands/regression.md) for a
   reproducible failure or [/implement](../../../.opencode/commands/implement.md)
   for an approved plan. `native-engineer` edits C++ implementation, tests
   and applications. `sdk-engineer` edits C headers and Python bindings.
   The parent integrates cross-component work.
4. For a measurement, `scientist` prepares an
   [experiment record](../../../.opencode/templates/experiment.md) with
   [/experiment](../../../.opencode/commands/experiment.md). Freeze criteria
   before [/benchmark](../../../.opencode/commands/benchmark.md). Keep raw
   inputs outside Git. Review adapters and paths before you approve execution.
5. Run [/verify-change](../../../.opencode/commands/verify-change.md) with
   `qualification`. Supply the scoped diff, baseline and evidence to
   [/scientific-review](../../../.opencode/commands/scientific-review.md).
   The [independent reviewer](../../../.opencode/agents/scientific-reviewer.md)
   reports defects or missing evidence. Repeat review after changes.
6. Use [/handoff](../../../.opencode/commands/handoff.md) to fill the
   [session record](../../../.opencode/templates/handoff.md). Update the
   existing initiative for material changes. Correct stale memory with
   verified evidence. Keep secrets and private inputs out of memory.
7. Examine the index. [/commit-message](../../../.opencode/commands/commit-message.md)
   drafts a [message](../../../.opencode/templates/commit.md) for staged work.
   Review scope and validation before you commit.

## Audit the documentation

Run [/docs-audit](../../../.opencode/commands/docs-audit.md) for a read-only
review. Fast CI runs the source audit on pull requests, pushes to `main`
and manual dispatch on GitHub-hosted `ubuntu-latest` runners. For the separate local
OpenCode automation, set the command to `make docs-audit` on Mondays at
09:00 UTC in the configured workspace. Replace the previous Python command.
Cloning the repository does not install or update that schedule.

- `make docs-audit` builds the C++20 auditor and checks indexed guides, catalogue-backed shell examples
  and local script references. It does not execute Markdown or evaluate
  arbitrary shell expansions.
- `make spec-check` checks active Markdown destinations and contract coverage.
- `make docs-check` checks public API comments.
- [Build the site](../../api.md) with `make docs-site` to check local links
  and anchors in generated guide pages. Remote availability requires separate review.

CI runs the synthetic demo and replay with a fixed sequence of commands.
Keep historical reproduction instructions clearly marked and link the current
procedure first. Add new guides to the [documentation map](../../README.md).
