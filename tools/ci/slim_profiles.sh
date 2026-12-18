#!/usr/bin/env bash
# Keep both profilers mandatory until the reviewed device comparison is complete.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd -P)
native=${1:?usage: slim_profiles.sh SLIM_CHECK PYTHON --candidate PATH --candidate-sha256 SHA ...}
py=${2:?missing isolated interpreter}
shift 2
status=0
"$native" profile "$@" || status=$?
bash "$root/tools/ci/replay_slim.sh" profile "$py" "$@"
exit "$status"
