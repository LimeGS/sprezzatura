#!/usr/bin/env bash
# Print the CLI image reference Studio should use, pulling or building it if needed.
#
# 1. WINDING_FIELD_CLI_IMAGE, when set (environment or .env), is used as given.
# 2. Otherwise the published image is pulled (CLI_DIGEST if pinned, else CLI_TAG)
#    and printed by its registry digest, so every service runs the same bytes.
# 3. If it cannot be pulled (not on ghcr.io yet, offline registry), it is built
#    on this host (CUDA build) from the release commit and printed as CLI_LOCAL_TAG; an image
#    already built under that tag is reused.
# Progress goes to stderr; only the reference goes to stdout.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=../deploy/cli-image.env
source "$ROOT/deploy/cli-image.env"

if [[ -z "${WINDING_FIELD_CLI_IMAGE:-}" && -f "$ROOT/.env" ]]; then
  # Compose reads .env itself; honour an override there too.
  WINDING_FIELD_CLI_IMAGE="$(sed -n 's/^WINDING_FIELD_CLI_IMAGE=//p' "$ROOT/.env" | tail -n 1)"
fi
if [[ -n "${WINDING_FIELD_CLI_IMAGE:-}" ]]; then
  printf '%s\n' "$WINDING_FIELD_CLI_IMAGE"
  exit 0
fi

published="$CLI_REPOSITORY:$CLI_TAG"
[[ -n "$CLI_DIGEST" ]] && published="$CLI_REPOSITORY@$CLI_DIGEST"

if docker pull --quiet "$published" >&2; then
  digest="$(docker image inspect --format '{{range .RepoDigests}}{{println .}}{{end}}' "$published" \
    | grep -m1 "^$CLI_REPOSITORY@sha256:" || true)"
  [[ -n "$digest" ]] || { echo "pulled $published but found no registry digest" >&2; exit 1; }
  printf '%s\n' "$digest"
  exit 0
fi

echo "CLI $CLI_VERSION image $published is not available; using a local build" >&2
if docker image inspect "$CLI_LOCAL_TAG" >/dev/null 2>&1; then
  label="$(docker image inspect --format '{{index .Config.Labels "studio.cli.source_commit"}}' "$CLI_LOCAL_TAG")"
  if [[ "$label" == "$CLI_SOURCE_COMMIT" ]]; then
    printf '%s\n' "$CLI_LOCAL_TAG"
    exit 0
  fi
fi
echo "building $CLI_LOCAL_TAG from $CLI_SOURCE_REPO at $CLI_SOURCE_COMMIT (CUDA; this takes a while)" >&2
DOCKER_BUILDKIT=1 docker build \
  --build-arg "BASE_IMAGE=$CLI_BUILD_BASE_IMAGE" \
  --build-arg "TORCH_VARIANT=$CLI_BUILD_TORCH_VARIANT" \
  --build-arg "NVIDIA_REQUIRE_CUDA=$CLI_BUILD_NVIDIA_REQUIRE_CUDA" \
  --label "studio.cli.source_commit=$CLI_SOURCE_COMMIT" \
  --tag "$CLI_LOCAL_TAG" \
  "$CLI_SOURCE_REPO#$CLI_SOURCE_COMMIT" >&2
printf '%s\n' "$CLI_LOCAL_TAG"
