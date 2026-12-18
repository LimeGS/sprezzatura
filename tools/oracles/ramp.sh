#!/usr/bin/env bash
# The paired run reopens the archived adapter and oracle after freeze.
set -euo pipefail
[[ $# == 5 && $1 == freeze ]] || { echo 'Usage: ramp.sh freeze PROTOCOL CORE NEW_ORACLE_ROOT NATIVE' >&2; exit 2; }
root=$(cd "$(dirname "$0")/../.." && pwd -P)
unset GIT_DIR GIT_WORK_TREE GIT_COMMON_DIR GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES
export GIT_NO_REPLACE_OBJECTS=1 GIT_NO_LAZY_FETCH=1
[[ $(git -C "$3" rev-parse 'HEAD^{tree}') == cf323dfb88c853c37ab8455d35453526a6cca561 ]]
[[ -z $(git -C "$3" status --porcelain) ]]
mkdir -- "$4"
git -C "$root" archive f89964d1b70e736351b575db274aaae8bbe5369a \
    tools/oracles/{ramp,oracle}.py tests/fixtures/oracle/ramp.{json,rows} | tar -xf - -C "$4"
(
    cd "$4"
    sha256sum --check --status <<'HASHES'
5f262a6e4bec7db002be6224cadde45c62fbbf33876dc8dbca58c24b5a496185  tools/oracles/ramp.py
8d1b8d11b531e45d435c899df51e28a1d13784d01559a75b097ce07993802373  tools/oracles/oracle.py
e9eb984394a137de0fdb8f885eefb6b0d1fa6bd2b07dfdd888fbe78a5d7b39f3  tests/fixtures/oracle/ramp.json
562ccd0d60ca3e1e5f3403243d0d72e98b350c6db38875ecd94089847e57d712  tests/fixtures/oracle/ramp.rows
HASHES
    mkdir -p build/benchmarks
    cp "$root/build/benchmarks/paired" build/benchmarks/
)
"${CORE_PYTHON:?Select the historical interpreter}" -IB "$4/tools/oracles/ramp.py" "$@"
