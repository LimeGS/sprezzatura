#!/usr/bin/env bash
# Package reviewed source trees. Python is needed only by the distribution build backend.
set -euo pipefail
shopt -s nullglob
export LC_ALL=C
unset TAR_OPTIONS UNZIP UNZIPOPT
usage='Usage: bash tools/packaging/packages.sh [--component core|studio|sdk | --with-reference] NEW_DIRECTORY'
case ${1:-} in
    --component)
        [[ $# == 3 && $2 =~ ^(core|studio|sdk)$ ]] || { echo "$usage" >&2; exit 2; }
        names=("$2"); shift 2 ;;
    --with-reference) names=(core sdk studio); shift ;;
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
        prefix=python/sprezzatura dist=sprezzatura version=0.0.1.dev0
    else
        prefix=$(jq -er ".sources.$name.prefix" provenance/active.lock.json)
        dist=$(jq -er ".sources.$name.repository" provenance/active.lock.json)
        dist=${dist##*/}
        version=$(jq -er ".sources.$name.version" provenance/active.lock.json)
    fi
    if [[ $name == core ]]; then
        revision=2a158bd47a8ef9ac188b89c1467e47cd8d433306
        pin=$(jq -er '.active_trees.core' provenance/import.json)
        git ls-tree -r "$revision:$prefix" | sed '/\.py$/d' > "$work/retained"
        git ls-tree -r "HEAD:$prefix" | cmp - "$work/retained"
    elif [[ $name == studio ]]; then
        pin=$(jq -er '.tree' provenance/studio.json)
    fi
    tree=$(git rev-parse --verify "$revision:$prefix")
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
    awk -v dist="$dist" -v version="$version" '
        {sub(/\r$/, "")}
        !NF {exit}
        /^Name: / {if (substr($0,7) != dist) exit 1; names++}
        /^Version: / {if (substr($0,10) != version) exit 1; versions++}
        tolower($0) ~ /^requires-dist:[[:space:]]*winding[-_.]+field([-_.]+cli)?([^a-z0-9_.-]|$)/ {exit 1}
        END {if (names != 1 || versions != 1) exit 1}
    ' "$work/metadata" || { echo "invalid $name distribution metadata" >&2; exit 1; }
    if [[ $name == core ]]; then grep -q '/WindingPilot/Energy\.lean$' "$work/members"; fi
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
