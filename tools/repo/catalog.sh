#!/usr/bin/env bash
# Reproduce the static inventory without importing components or modifying source checkouts.
set -euo pipefail

build_catalog() {
    c++ -std=c++20 -Wall -Wextra -Werror "$1/tools/repo/catalog.cpp" -lcrypto -lz -o "$2"
}

catalog() (
    local root=$1 binary=$2 work=$3
    shift 3
    unset CDPATH TAR_OPTIONS GZIP
    local usage='Usage: catalog.sh [--check] [--sources PARENT]'
    local check=false core=$root/components/core studio=$root/studio external=false
    local py
    while (($#)); do
        case $1 in
            --help|-h) echo "$usage"; exit ;;
            --check) check=true ;;
            --sources=*) set -- --sources "${1#*=}" "${@:2}"; continue ;;
            --sources)
                [[ $# -gt 1 && $2 != --* ]] || { echo "$usage" >&2; exit 2; }
                external=true
                core=${2:-.}/winding-field
                studio=${2:-.}/winding-field-studio
                shift ;;
            *) echo "$usage" >&2; exit 2 ;;
        esac
        shift
    done
    py=$(command -v "${PYTHON:-python3.12}")
    if [[ $py != /* ]]; then py=$PWD/$py; fi
    local ref=2a158bd47a8ef9ac188b89c1467e47cd8d433306:components/core pin tree
    local -a git=(git --no-replace-objects -C "$root")
    if ! $external; then
        pin=$(jq -er .active_trees.core "$root/provenance/import.json")
        tree=$("${git[@]}" rev-parse --verify "$ref") ||
            { echo 'missing Core archive; use a full Git clone' >&2; exit 1; }
        [[ $tree == "$pin" ]] || { echo 'archived Core tree drift' >&2; exit 1; }
        "${git[@]}" ls-tree -rz "$ref" | grep -zv '\.py$' > "$work/retained"
        "${git[@]}" ls-tree -rz HEAD:components/core > "$work/live"
        cmp -s "$work/retained" "$work/live" || { echo 'retained Core tree drift' >&2; exit 1; }
        mkdir "$work/archive"
        "${git[@]}" archive "$ref" '*.py' | tar -x -C "$work/archive"
        "${git[@]}" ls-tree -rz --name-only "$ref" | grep -z '\.py$' > "$work/archived"
    fi
    # Use the standard TOML decoder only. All inventory rules live in the native checker.
    toml() {
        "$py" -I -B -S -c 'import json,sys,tomllib; json.dump(tomllib.load(sys.stdin.buffer),sys.stdout)' < "$1"
    }
    scan() (
        local owner=$1 path=$2 name parent
        local -a files=()
        [[ ! -L $path ]] || { echo "Unexpected symlink $path" >&2; exit 1; }
        cd -- "$path"
        git --no-replace-objects --no-optional-locks -c core.fsmonitor=false ls-files -z -- . > "$work/$owner.files"
        grep -zxq 'pyproject\.toml' "$work/$owner.files" ||
            { echo "Missing tracked project manifest under $path" >&2; exit 1; }
        while IFS= read -r -d '' name; do
            parent=$name
            while :; do
                [[ ! -L $parent ]] || { echo "Unexpected symlink $path/$parent" >&2; exit 1; }
                [[ $parent == */* ]] || break
                parent=${parent%/*}
            done
            [[ -f $name ]] || { echo "Missing regular file $path/$name" >&2; exit 1; }
            if [[ $name == *.py ]]; then files+=("$name"); fi
        done < "$work/$owner.files"
        toml pyproject.toml > "$work/$owner.project"
        if [[ $owner == studio ]]; then
            [[ -f uv.lock && ! -L uv.lock ]]
            toml uv.lock > "$work/lock"
        elif ! $external; then
            ((${#files[@]} == 0)) || { echo 'retained Core tree drift' >&2; exit 1; }
            mapfile -d '' -t files < "$work/archived"
            for name in "${files[@]}"; do
                [[ ! -L $name ]] || { echo "Unexpected symlink $path/$name" >&2; exit 1; }
            done
            cd "$work/archive"
        fi
        "$py" -I -B -S "$root/studio/tools/catalog_ast.py" "${files[@]}" > "$work/$owner.python"
    )
    scan core "$core"
    scan studio "$studio"
    "$binary" "$work" "$core" "$studio" > "$work/summary"
    local destination=$root/records/inventory status=PASS
    if $check; then
        if [[ ! -f $destination/catalog.json.gz || ! -f $destination/dependencies.csv ]] ||
            ! gzip -dc "$destination/catalog.json.gz" | cmp -s - "$work/catalog.json" ||
            ! cmp -s "$destination/dependencies.csv" "$work/dependencies.csv"; then
            status=FAIL
        fi
    else
        [[ ! -L $root/records && ! -L $destination ]]
        mkdir -p "$destination"
        mv -fT "$work/catalog.json.gz" "$destination/catalog.json.gz"
        mv -fT "$work/dependencies.csv" "$destination/dependencies.csv"
    fi
    local summary
    summary=$(<"$work/summary")
    printf '%s, "status": "%s"}\n' "${summary%\}}" "$status"
    [[ $status == PASS ]]
)

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    root=$(cd "$(dirname "$0")/../.." && pwd -P)
    work=$(mktemp -d)
    work=$(cd "$work" && pwd -P)
    trap 'rm -rf -- "$work"' EXIT
    build_catalog "$root" "$work/catalog"
    catalog "$root" "$work/catalog" "$work" "$@"
fi
