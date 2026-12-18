#!/usr/bin/env bash
# SDK-072 compares the live worker with the original PyTorch adapter.
set -euo pipefail
[[ $# == 2 ]] || { echo 'Usage: fibre.sh SCIENCE_PYTHON WORKER' >&2; exit 2; }
root=$(cd "$(dirname "$0")/../.." && pwd -P)
unset GIT_DIR GIT_WORK_TREE GIT_COMMON_DIR GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES
export GIT_NO_REPLACE_OBJECTS=1 GIT_NO_LAZY_FETCH=1
GIT_DIR=$(git -C "$root" rev-parse --absolute-git-dir)
export GIT_DIR
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
script=tests/integration/pinned_fibre_oracle.py
git cat-file blob "c5ec3d119280508e00774d982c7fabbbadad0b45:$script" > "$work/probe.py"
echo "0450b230610f8c0522c4be57bfc588f05aaaec9e36e04e2ec0ae76a1786aa9c5  $work/probe.py" | sha256sum --check --status
CUDA_VISIBLE_DEVICES='' "$1" -IB "$work/probe.py" "$2"
