---
description: Check Hindsight coverage against the current checkout
agent: plan
---
Topic: $ARGUMENTS (default: queue rejection, CLI-047).

Follow AGENTS.md. Use hindsight_search_pages, hindsight_list_pages and
hindsight_read_page. Check the best relevant claim against a current contract
and its implementation. Cite the page, paths and revision. Report agreement,
conflicts and unanswered questions separately.

Use hindsight_sync_status and hindsight_diagnose. Report only the workspace
match, bank, enabled state, sync flag, Git seed, diff count and target, chats,
survey baseline, survey count, pages and active operations. Distinguish disabled
sources from unknown coverage. A sync flag alone cannot establish completeness.
If a tool is unavailable, mark its evidence missing and continue locally.
Do not expose credentials, change settings or edit the checkout.
