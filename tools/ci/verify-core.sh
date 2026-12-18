#!/usr/bin/env bash
# Run the pinned verifier against a standalone Core checkout with its own baseline.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
repo=$(git -C "${1:?usage: verify-core.sh CORE_CHECKOUT [verifier options]}" rev-parse --show-toplevel)
shift
test "$repo" != "$root"
py=${PYTHON:-python3.12}
"$py" -I "$root/tools/repo/sources.py" --prepare-core
exec "$py" -I "$root/components/core/tools/verify.py" --repo "$repo" "$@"
