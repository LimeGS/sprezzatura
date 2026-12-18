#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
build=${BUILD:-build/inventory}
make -s -j1 -f tools/repo/science_inventory.mk BUILD="$build" all >&2
exe=$build/science_inventory
if [[ ${1:-} == --help || ${1:-} == -h ]]; then exec "$exe" --help; fi

tmp=$(mktemp -d "$build/scan.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
export GIT_NO_REPLACE_OBJECTS=1
tree=$(bash tools/repo/sources.sh --core-tree)
pin=$(jq -er '.active_trees.core' provenance/import.json)
[[ $tree =~ ^[0-9a-f]{40}$ && $tree == "$pin" ]] || { echo 'archived Core tree drift' >&2; exit 2; }
mkdir "$tmp/core"
git ls-tree -rz "$tree:src" > "$tmp/modules"
while IFS=$'\t' read -r -d '' meta name; do
    [[ $meta == '100644 blob '* && $name == *.py && $name != */* ]] || exit 2
    git cat-file blob "${meta##* }" > "$tmp/core/$name"
done < "$tmp/modules"
sdk=python/sprezzatura/src/sprezzatura
[[ -d $sdk ]] || { echo "missing source directory $sdk" >&2; exit 2; }
shopt -s globstar dotglob nullglob
"${PYTHON:-python3.12}" -I -B python/sprezzatura/tests/definition_ast.py \
    "$tmp/core/"*.py "$sdk"/**/*.py | "$exe" "$tmp/core" "$@"
