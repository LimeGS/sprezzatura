---
description: Check documentation drift against the checkout without editing it
agent: qualification
subagent: true
---
Scope: $ARGUMENTS (default: operational documentation).

Run make docs-audit PYTHON=python3.12 with approval. Compare current
instructions with the native catalogue, installed command names, worker,
packaging and deployment entry points. Treat historical examples separately.
Report stale claims with file, line, evidence and impact. Identify untested
examples and unavailable checks. Do not edit, commit or publish.
