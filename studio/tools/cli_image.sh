#!/usr/bin/env bash
# Resolve the same candidate image for the science service and job containers.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -z "${WINDING_FIELD_CLI_IMAGE:-}" && -f "$ROOT/.env" ]]; then
  # Compose reads .env itself; honour an override there too.
  WINDING_FIELD_CLI_IMAGE="$(sed -n 's/^WINDING_FIELD_CLI_IMAGE=//p' "$ROOT/.env" | tail -n 1)"
fi
if [[ -n "${WINDING_FIELD_CLI_IMAGE:-}" ]]; then
  printf '%s\n' "$WINDING_FIELD_CLI_IMAGE"
  exit 0
fi

echo 'Set WINDING_FIELD_CLI_IMAGE to the candidate CUDA CLI image. See docs/RUNBOOK.md.' >&2
exit 1
