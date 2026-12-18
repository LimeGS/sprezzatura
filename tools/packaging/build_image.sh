#!/usr/bin/env bash
# Stage the SDK separately from the tracked C++ worker build context.
set -euo pipefail
export LC_ALL=C
unset TAR_OPTIONS
shopt -s nullglob dotglob
fail() { echo "$*" >&2; exit 1; }

verify_wheel() {
    local name=$1 tree=$2 target=$3 version digest
    local wheels=("$packages/$name"/*.whl)
    if [[ $name == core ]]; then
        git show "$revision:provenance/import.json" |
            jq -e --arg tree "$tree" '.active_trees.core == $tree' >/dev/null &&
            jq -e --arg tree "$tree" '.active_trees.core == $tree' provenance/import.json >/dev/null ||
            fail 'unreviewed core tree'
        git ls-tree -rz "$tree" | grep -zv '\.py$' > "$work/retained"
        git ls-tree -rz "$revision:components/core" | cmp -s - "$work/retained" ||
            fail 'retained Core tree drift'
    fi
    # Both tracked projects declare a literal version in [project].
    version=$(git show "$tree:pyproject.toml" | awk '
        /^\[/ {project = ($0 == "[project]")}
        project && /^version = "[a-zA-Z0-9.+_-]+"$/ {print substr($0,12,length($0)-12); versions++}
        END {if (versions != 1) exit 1}
    ') || fail "invalid $name project version"
    if [[ $name == core ]]; then
        git show "$revision:provenance/active.lock.json" |
            jq -e --arg version "$version" '.sources.core.version == $version' >/dev/null ||
            fail 'core version differs from active lock'
    fi
    jq -e --arg name "$name" --arg tree "$tree" '.[$name].source_tree == $tree' \
        "$work/index" >/dev/null || fail "stale $name source tree"
    [[ ${#wheels[@]} == 1 ]] || fail "expected one $name wheel"
    digest=$(jq -er --arg name "$name" --arg file "${wheels[0]##*/}" \
        '.[$name].artifacts[$file].sha256 | select(type=="string" and test("^[0-9a-f]{64}\\z"))' \
        "$work/index") || fail "$name wheel hash mismatch"
    bash tools/packaging/wheel_record.sh "$name" "${wheels[0]}" "$tree" "$digest" "$version" \
        "$target" > "$work/$name.json"
    printf './%s/%s --hash=sha256:%s\n' "$name" "${wheels[0]##*/}" "$digest" > "$work/$name.pin"
}

stage() {
    local sdk tree part source name sha
    local parts=(CMakeLists.txt apps/native engine studio/deploy/Dockerfile)
    mkdir "$candidate" "$dest/src"
    jq -es 'if length == 1 and (.[0] | type == "object") then .[0]
            else error("invalid package index") end' "$packages/packages.json" > "$work/index"
    if jq -e 'has("cli")' "$work/index" >/dev/null; then fail 'retired CLI in package index'; fi
    jq -e 'has("sdk")' "$work/index" >/dev/null || fail 'incomplete science package index'
    if jq -e 'has("core")' "$work/index" >/dev/null; then
        tree=$(git rev-parse --verify 2a158bd47a8ef9ac188b89c1467e47cd8d433306:components/core) ||
            fail 'missing Core archive; use a full Git clone'
        verify_wheel core "$tree" "$work/reference"
    elif [[ -e $packages/core || -L $packages/core || -e $packages/reference.txt || -L $packages/reference.txt ]]; then
        fail 'unindexed reference artifacts'
    fi
    sdk=$(git rev-parse --verify "$revision:python/sprezzatura")
    verify_wheel sdk "$sdk" "$candidate/sdk"
    if [[ -f $work/core.pin ]]; then
        cat "$work/core.pin" "$work/sdk.pin" | cmp -s - "$packages/reference.txt" ||
            fail 'unexpected reference wheel pins'
    fi
    cmp -s "$work/sdk.pin" "$packages/science.txt" || fail 'unexpected science wheel pins'
    cp "$work/sdk.pin" "$candidate/science.txt"

    for part in "${parts[@]}"; do
        tree=$(git rev-parse --verify "$revision:$part")
        jq -n --arg part "$part" --arg tree "$tree" '{($part):$tree}'
    done > "$work/native"
    git ls-tree -r "$revision" -- "${parts[@]}" | awk '$1 !~ /^100(644|755)$/ || $2!="blob" {exit 1}'
    git archive "$revision" "${parts[@]}" | tar -xf - -C "$dest/src"
    for source in deploy/native/verify_native.sh python/sprezzatura/verify_runtime.py; do
        name=${source##*/}
        git show "$revision:$source" > "$candidate/$name"
        sha=$(sha256sum < "$candidate/$name")
        jq -n --arg name "$name" --arg sha "${sha%% *}" '{($name):$sha}'
    done > "$work/verifiers"
    jq -Sc --arg revision "$revision" --slurpfile native "$work/native" \
        --slurpfile verifiers "$work/verifiers" \
        '{$revision,variant:"cpu",sdk:.,native_sources:($native|add),verifiers:($verifiers|add)}' \
        "$work/sdk.json" > "$candidate/science.json"
}

build() {
    local dest=$1 revision=$2 verifier_sha=$3 checker sha image expected actual
    local tag="sprezzatura-worker:cpu-$revision"
    local run=(docker run --rm --network none --read-only --entrypoint)
    # Preserve trailing newlines and hash the exact script passed to /bin/sh.
    checker=$(tr '\000' '?' < "$dest/candidate/verify_native.sh" && printf .)
    checker=${checker%.}
    sha=$(printf '%s' "$checker" | sha256sum)
    [[ ${sha%% *} == "$verifier_sha" ]] || fail 'staged native verifier differs from Git'
    (cd "$dest/src" && docker buildx build --load --tag "$tag" --target worker \
        --build-context engine_src=. --file studio/deploy/Dockerfile .) >&2
    # Bash strips NULs in command substitution. Keep malformed identities invalid.
    image=$(docker image inspect --format '{{.Id}}' "$tag" | tr '\000' '?')
    [[ $image =~ ^sha256:[0-9a-f]{64}$ ]] || fail 'expected a local Docker image ID'
    expected=$("${run[@]}" cat "$image" /usr/share/doc/sprezzatura/engine.sha256 | tr '\000' '?')
    actual=$("${run[@]}" /bin/sh "$image" -c "$checker" verify_native.sh worker \
        /usr/local /usr/share/doc/sprezzatura | tr '\000' '?')
    [[ $expected =~ ^[0-9a-f]{64}$ && $actual == "$expected  /usr/local/bin/sprezzatura" ]] ||
        fail 'native runtime identity mismatch'
    "${run[@]}" /usr/local/bin/sprezzatura "$image" --help >&2
    jq -n --arg local_image_id "$image" --arg tag "$tag" --arg binary_sha256 "$expected" \
        '{$local_image_id,$tag,$binary_sha256}'
}

main() {
    local usage='Usage: bash tools/packaging/build_image.sh PACKAGES [--variant cpu] [--stage-only NEW_DIRECTORY]'
    local packages='' dest='' variant=cpu revision candidate verifier_sha
    while (($#)); do
        case $1 in
            -h|--help) echo "$usage"; exit 0 ;;
            --stage-only) dest=${2:?missing stage directory}; shift ;;
            --stage-only=?*) dest=${1#*=} ;;
            --variant) variant=${2:?missing variant}; shift ;;
            --variant=?*) variant=${1#*=} ;;
            -*) fail "$usage" ;;
            *) [[ -z $packages ]] || fail "$usage"; packages=$1 ;;
        esac
        shift
    done
    [[ $variant == cpu ]] || fail 'the Studio worker image currently supports CPU only'
    [[ -n $packages ]] || fail "$usage"
    packages=$(realpath -e -- "$packages")
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    if [[ -n $dest ]]; then
        mkdir -- "$dest"
        dest=$(realpath -e -- "$dest")
    else
        dest=$work
    fi
    candidate=$dest/candidate
    cd "$(dirname "$0")/../.."
    revision=$(git rev-parse --verify HEAD)
    stage
    if [[ $dest == "$work" ]]; then
        verifier_sha=$(git show "$revision:deploy/native/verify_native.sh" | sha256sum)
        build "$dest" "$revision" "${verifier_sha%% *}" > "$work/image"
    else
        echo '{"build":"NOT_RUN"}' > "$work/image"
    fi
    jq -Sc --slurpfile image "$work/image" '{context:.,image:$image[0]}' "$candidate/science.json"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then main "$@"; fi
