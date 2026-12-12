#!/usr/bin/env bash
# Prefer Docker Compose; fall back to the host stack when no daemon is running.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if docker info >/dev/null 2>&1; then
  # Published CLI image by digest, or a local build when ghcr.io does not have it.
  WINDING_FIELD_CLI_IMAGE="$(tools/cli_image.sh)"
  export WINDING_FIELD_CLI_IMAGE
  echo "CLI image: $WINDING_FIELD_CLI_IMAGE"
  docker compose up --build -d
  echo "compose stack starting; web http://127.0.0.1:${STUDIO_WEB_PORT:-8080}"
else
  echo "Docker daemon unavailable; starting the host development stack" >&2
  exec tools/local_stack.sh start
fi
