#!/usr/bin/env bash
# Build the expected Python installation from reviewed Git trees, never from RECORD.
set -euo pipefail
shopt -s inherit_errexit
export LC_ALL=C
unset TAR_OPTIONS
probes=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../python/sprezzatura/tests" && pwd -P)
py=$(command -v "${PYTHON:-python3.12}")
if [[ $py != /* ]]; then py=$PWD/$py; fi

fail() { echo "$*" >&2; exit 1; }

inventory() {
    local name=$1 scope=$2 pin revision=HEAD path rel directory package
    local -a paths=(src)
    local -A packages=()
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
        git ls-tree -rz "$revision:$prefix" | sed -z '/\.py$/d' > "$work/retained"
        git ls-tree -rz "HEAD:$prefix" | cmp - "$work/retained" || fail "retained Core tree drift"
        paths+=(lean-verification)
    elif [[ $name == studio ]]; then
        pin=$(jq -er '.tree' provenance/studio.json)
    fi
    tree=$(git rev-parse --verify "$revision:$prefix")
    git status --porcelain -- "$prefix" > "$work/status"
    [[ ! -s $work/status && ( $name == sdk || $tree == "$pin" ) ]] ||
        fail "$name: unreviewed source tree"
    project=$work/project.json
    "$py" -I -B "$probes/installed_identity.py" --manifest "$PWD/$prefix/pyproject.toml" > "$project"
    jq -es --arg dist "$dist" --arg version "$version" \
        'length == 1 and .[0].name == $dist and .[0].version == $version' "$project" >/dev/null ||
        fail "$name: source metadata mismatch"

    if [[ $name == studio ]]; then
        paths=()
        jq -r '.directories | to_entries[] | [.key, .value] | @tsv' "$project" > "$work/dirs"
        while IFS=$'\t' read -r package directory; do
            packages[$directory]=$package
            paths+=("$directory")
        done < "$work/dirs"
        ((${#paths[@]})) || fail "empty Studio package inventory"
    fi
    # Only materialize the archived modules and Lean resources, in one Git invocation.
    local base=$PWD/$prefix
    if [[ $name == core ]]; then
        base=$work/archive
        mkdir "$base"
        git archive "$tree" -- "${paths[@]}" | tar -xf - -C "$base"
    fi
    git ls-tree -rz --name-only "$tree" -- "${paths[@]}" > "$work/tracked"
    while IFS= read -r -d '' path; do
        case $path in
            src/*) rel=${path#src/} ;;
            lean-verification/*)
                case $path in
                    *.lean|*.py|*/lean-toolchain|*/lake-manifest.json) ;;
                    *.md) [[ $scope == wheel ]] || continue ;;
                    *) continue ;;
                esac
                rel=winding_field_verification/${path#*/} ;;
            *)
                rel=
                for directory in "${paths[@]}"; do
                    if [[ $path == "$directory/"* ]]; then
                        rel=${packages[$directory]}/${path#"$directory"/}
                        break
                    fi
                done ;;
        esac
        [[ $rel =~ ^[a-zA-Z0-9_./+-]+$ && -f $base/$path && ! -L $base/$path ]] ||
            fail "invalid package resource: $path"
        printf '%s\t%s\n' "$rel" "$path"
    done < "$work/tracked" | sort > "$work/files"
    [[ -s $work/files ]] || fail "empty source manifest for $name"

    # Hash sorted installation paths, NUL separators and raw source digests before probing.
    local -a destinations=() sources=()
    local hash
    while IFS=$'\t' read -r rel path; do
        destinations+=("$rel")
        sources+=("$path")
    done < "$work/files"
    file_count=${#destinations[@]}
    payload=$(
        cd "$base"
        sha256sum -- "${sources[@]}" | cut -c1-64 | sed 's/../\\x&/g' |
            for rel in "${destinations[@]}"; do
                read -r hash || exit 1
                printf '%s\0%b' "$rel" "$hash"
            done | sha256sum
    )
    payload=${payload%% *}
    jq -Rn --arg base "$base" --slurpfile project "$project" \
        '[$project[0], (reduce inputs as $line ({};
            ($line | split("\t")) as [$rel,$path] | .[$rel] = ($base + "/" + $path)))]' \
        < "$work/files" > "$work/request"
}

check_receipt() {
    local fields=(files name payload_sha256 version)
    if [[ $1 == wheel ]]; then
        fields+=(dependencies installed_bytes metadata_peak_rss_bytes metadata_ready_ns scripts)
    fi
    jq -es --arg dist "$dist" --arg version "$version" --argjson count "$file_count" \
        --arg payload "$payload" --args '
        if length == 1 and (.[0] |
            keys == ($ARGS.positional | sort) and
            .name == $dist and .version == $version and
            .files == $count and .payload_sha256 == $payload)
        then .[0] else error("\($dist): invalid installed receipt") end' "${fields[@]}"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    [[ $# == 2 && $1 == --root ]] || fail "Usage: bash $0 --root CHECKOUT"
    cd -P -- "$2"
    [[ -f components/core/pyproject.toml ]] || fail "missing components/core/pyproject.toml"
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    for name in core sdk; do
        inventory "$name" installed
        "$py" -I -B "$probes/installed_identity.py" --installed < "$work/request" | check_receipt installed
    done > "$work/components"
    jq -s '{status:"PASS", components:.}' "$work/components"
fi
