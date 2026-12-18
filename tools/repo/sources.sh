#!/usr/bin/env bash
# Audit pinned Git sources or recover the optional historical Core reference.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd -P)
src=$root/tools/repo/sources.cpp
mkdir -p "$root/build/repo"
tmp=$(mktemp -d "$root/build/repo/sources.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
export TMPDIR=$tmp GIT_OPTIONAL_LOCKS=0 GIT_NO_REPLACE_OBJECTS=1 GIT_NO_LAZY_FETCH=1
export GIT_ALLOW_PROTOCOL=none GIT_LITERAL_PATHSPECS=1
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES
bin=$root/build/repo/sources-$(git -C "$root" hash-object --no-filters "$src")
if [[ ! -x $bin ]]; then
    "${CXX:-c++}" -std=c++20 -Wall -Wextra -Werror "$src" -lcrypto -o "$tmp/sources"
    mv -f "$tmp/sources" "$bin"
fi
"$bin" "$root" "$tmp" "$@"
