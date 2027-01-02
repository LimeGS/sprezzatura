#!/usr/bin/env bash
# Package reviewed source trees. Python is needed only by the distribution build backend.
set -euo pipefail
shopt -s nullglob
export LC_ALL=C
unset TAR_OPTIONS UNZIP UNZIPOPT
usage='Usage: bash tools/packaging/packages.sh [--component studio|sdk] NEW_DIRECTORY'
case ${1:-} in
    --component)
        [[ $# == 3 && $2 =~ ^(studio|sdk)$ ]] || { echo "$usage" >&2; exit 2; }
        names=("$2"); shift 2 ;;
    --help|-h) echo "$usage"; exit 0 ;;
    *) names=(sdk studio) ;;
esac
[[ $# == 1 && -n $1 && $1 != -* && ! -L $1 ]] || { echo "$usage" >&2; exit 2; }
out=$(realpath -m -- "$1")
mkdir -p -- "$(dirname "$out")"
mkdir -- "$out"
py=$(command -v "${PYTHON:-python3.12}")
if [[ $py != /* ]]; then py=$PWD/$py; fi
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

build() {
    local name=$1 revision=HEAD project=$work/$1 dest=$out/$1 prefix dist version tree pin epoch file sha
    if [[ $name == sdk ]]; then
        prefix=python/sprezzatura dist=sprezzatura
    else
        prefix=$(jq -er ".sources.$name.prefix" provenance/active.lock.json)
        dist=$(jq -er ".sources.$name.repository" provenance/active.lock.json)
        dist=${dist##*/}
        version=$(jq -er ".sources.$name.version" provenance/active.lock.json)
    fi
    if [[ $name == studio ]]; then
        pin=$(jq -er '.tree' provenance/studio.json)
    fi
    tree=$(git rev-parse --verify "$revision:$prefix")
    if [[ $name == sdk ]]; then
        version=$(git show "$tree:pyproject.toml" | "$py" -I -c 'import sys, tomllib; print(tomllib.loads(sys.stdin.read())["project"]["version"])')
        [[ -n $version ]] || { echo "missing sdk version in $prefix/pyproject.toml" >&2; exit 1; }
    fi
    git status --porcelain -- "$prefix" > "$work/status"
    [[ ! -s $work/status && ( $name == sdk || $tree == "$pin" ) ]] ||
        { echo "unreviewed tree $name" >&2; exit 1; }
    mkdir "$project" "$dest"
    git ls-tree -r "$tree" | awk '$1 !~ /^100(644|755)$/ || $2!="blob" {exit 1}'
    git archive "$tree" | tar -xf - -C "$project"
    epoch=$(git log -1 --format=%ct "$revision" -- "$prefix")
    SOURCE_DATE_EPOCH=$epoch "$py" -I -m build --no-isolation --outdir "$dest" "$project" >&2
    local wheels=("$dest"/*.whl) sources=("$dest"/*.tar.gz)
    [[ ${#wheels[@]} == 1 && ${#sources[@]} == 1 ]] || exit 1
    unzip -Z1 "${wheels[0]}" > "$work/members"
    [[ $(grep -c '\.dist-info/METADATA$' "$work/members") == 1 ]]
    unzip -p "${wheels[0]}" '*.dist-info/METADATA' > "$work/metadata"
    awk -v dist="$dist" -v version="$version" -f tools/packaging/metadata.awk "$work/metadata" ||
        { echo "invalid $name distribution metadata" >&2; exit 1; }
    for file in "${wheels[0]}" "${sources[0]}"; do
        sha=$(sha256sum < "$file")
        jq -n --arg file "${file##*/}" --arg sha "${sha%% *}" --argjson bytes "$(stat -c%s "$file")" \
            '{($file):{sha256:$sha,bytes:$bytes}}'
    done | jq -s --arg name "$name" --arg tree "$tree" '{($name):{source_tree:$tree,artifacts:add}}'
}

for name in "${names[@]}"; do build "$name"; done > "$work/artifacts"
jq -s add "$work/artifacts" > "$out/packages.json"
if (( ${#names[@]} > 1 )); then
    bash tools/packaging/package-cpp.sh --output "$out/native"
    bash tools/qualification/release_inputs.sh "$out" >&2
fi
cat "$out/packages.json"
