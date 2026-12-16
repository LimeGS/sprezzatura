#!/usr/bin/env bash
# Private C++ source snapshot and optional CLI/SDK installation. GNU/Linux.
set -euo pipefail
export LC_ALL=C
unset DESTDIR TAR_OPTIONS GZIP
umask 022

usage() {
    echo 'Usage: bash tools/packaging/package-cpp.sh --output NEW_DIR [--build EXISTING_BUILD_DIR]'
}
fail() {
    echo "package-cpp: $*" >&2
    exit 1
}

output=
build=
while (( $# )); do
    case $1 in
        --help|-h) usage; exit 0 ;;
        --output|--build)
            [[ $# -ge 2 && -n $2 && $2 != --* ]] || fail "missing directory for $1"
            if [[ $1 == --output ]]; then
                [[ -z $output ]] || fail "duplicate --output"
                output=$2
            else
                [[ -z $build ]] || fail "duplicate --build"
                build=$(realpath -e -- "$2")
                [[ -f $build/cmake_install.cmake ]] || fail "expected a configured CMake build"
            fi
            shift 2 ;;
        *) usage >&2; fail "unknown argument $1" ;;
    esac
done
[[ -n $output ]] || fail "missing --output"
[[ ! -e $output && ! -L $output ]] || fail "output already exists"
epoch=${SOURCE_DATE_EPOCH:-0}
[[ $epoch =~ ^[0-9]+$ ]] || fail "invalid SOURCE_DATE_EPOCH"

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
parent=$(dirname -- "$output")
mkdir -p -- "$parent"
parent=$(realpath -e -- "$parent")
output=$parent/$(basename -- "$output")
work=$(mktemp -d "$parent/.package-cpp.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/release"
cd "$root"

source_dir=$work/sprezzatura-cpp-source
component=components/cli/src/winding_field

# Read regular files from the index, never a recursive copy of the checkout.
# This excludes local caches, credentials, build trees and unstaged edits.
git ls-files --error-unmatch --stage -z -- CMakeLists.txt apps/native engine \
    "$component/native/predicates.cpp" "$component/native/predicates.h" "$component/native/geometry.cpp" "$component/native/qual_spline.cpp" \
    "$component/flattening/slim_cuda.cu" tests/scripts/native.sh \
    'tests/scripts/native-*.sh' tests/fixtures/oracle/coupled.rows docs/ref/native.md docs/ref/workflow-sdk.md ':(glob)docs/**/native-*.md' \
    components/{cli,core}/LICENSE components/cli/THIRD_PARTY.md 'components/cli/licenses/*.txt' \
    > "$work/index"
common=()
headers=()
while IFS= read -r -d '' entry; do
    path=${entry#*$'\t'}
    case $path in
        engine/*|apps/native/*)
            case $path in
                */CMakeLists.txt|*.cmake|*.cpp|*.cu|*.cuh|*.hpp|*.h|engine/tests/ramp.rows) ;;
                engine/cmake/SprezzaturaConfig.cmake.in|apps/native/catalogue.json) ;;
                apps/native/sdk.map|apps/native/sdk.exports|apps/native/README.md|apps/native/Dockerfile) ;;
                *) continue ;;
            esac ;;
        docs/*|*/LICENSE|*/THIRD_PARTY.md|*/licenses/*.txt) common+=("$path") ;;
    esac
    case ${entry%% *} in
        100644|100755) ;;
        *) fail "expected a regular source file at $path" ;;
    esac
    case $path in
        engine/include/wf/*|engine/include/sprezzatura/*) headers+=("${path#engine/}") ;;
    esac
    printf '%s\0' "$path"
done < "$work/index" > "$work/files"
mkdir "$source_dir"
git checkout-index --prefix="$source_dir/" -z --stdin < "$work/files"
[[ -f $source_dir/engine/src/workflow/CMakeLists.txt ]] || fail "missing C++ workflow"

archive() {
    local name=${1##*/}
    tar --sort=name --mtime="@$epoch" --owner=0 --group=0 --numeric-owner \
        --mode='u+rwX,go+rX,go-w' -C "$work" -cf - "$name" \
        | gzip -n > "$work/release/$name.tar.gz"
}
mv "$source_dir/apps/native/README.md" "$source_dir/README.md"
mv "$source_dir/apps/native/Dockerfile" "$source_dir/Dockerfile"
bash tests/scripts/check-native-image.sh "$source_dir"
archive "$source_dir"

if [[ -n $build ]]; then
    install_dir=$work/install
    enabled() {
        grep -Fxq "$1=1" "$build/cpp-components.txt"
    }
    [[ -f $build/CMakeCache.txt ]] || fail "missing CMake cache"
    for feature in NN CUDA CUDSS; do
        grep -Exq "$feature=[01]" "$build/cpp-components.txt" || fail "reconfigure the workflow build"
    done
    for part in cpp cpp-sdk cpp-solver cpp-cuda cpp-cudss; do
        cmake --install "$build" --prefix "$install_dir" --component "$part"
    done
    # A directory install can pick up local files. Admit only known outputs
    # and public headers identical to the source snapshot.
    special=$(find "$install_dir" ! -type d ! -type f -print -quit)
    [[ -z $special ]] || fail "non-regular file in CMake installation"
    [[ -x $install_dir/bin/sprezzatura ]] || fail "missing CLI executable"
    [[ -x $install_dir/bin/sprezzatura-native ]] || fail "missing prepared solver"
    for header in "${headers[@]}"; do
        cmp "$install_dir/$header" "$source_dir/engine/$header"
    done
    cmp "$install_dir/share/sprezzatura/catalogue.json" "$source_dir/apps/native/catalogue.json"
    cmake_dir=lib/cmake/Sprezzatura
    configs=("$install_dir/$cmake_dir"/SprezzaturaTargets-*.cmake)
    [[ ${#configs[@]} == 1 && -s ${configs[0]} ]] || fail "expected a single CMake target configuration"
    sdk=(lib/libwf_{cpu,workflow}.a lib/libsprezzatura.so share/sprezzatura/catalogue.json
        "$cmake_dir"/Sprezzatura{Config,Targets}.cmake "$cmake_dir/${configs[0]##*/}" "${headers[@]}")

    package() {
        local dest=$work/$1
        shift
        mkdir "$dest"
        (cd "$install_dir" && cp --parents "$@" "$dest/")
        (cd "$source_dir" && cp --parents "${common[@]}" README.md "$dest/")
        archive "$dest"
    }
    # A field solve with saved inputs does not need the model worker or the SDK.
    package sprezzatura-solver bin/sprezzatura-native
    package sprezzatura-reconstruction bin/sprezzatura
    for feature in CUDA CUDSS; do
        if enabled "$feature"; then
            plugin=lib/libwf_${feature,,}.so
            [[ -s $install_dir/$plugin ]] || fail "missing $plugin"
            package "sprezzatura-${feature,,}" "$plugin"
        elif [[ -e $install_dir/lib/libwf_${feature,,}.so ]]; then
            fail "unexpected $feature plugin"
        fi
    done
    # Preserve the combined and CLI distributions, including the configured worker.
    cli=(bin/sprezzatura)
    if enabled NN; then
        [[ -x $install_dir/bin/sprezzatura-nn ]] || fail "missing model worker"
        package sprezzatura-nn bin/sprezzatura-nn
        cli+=(bin/sprezzatura-nn)
    elif [[ -e $install_dir/bin/sprezzatura-nn ]]; then
        fail "unexpected model worker"
    fi
    package sprezzatura-cpp "${cli[@]}" "${sdk[@]}"
    package sprezzatura-cli "${cli[@]}"
    package sprezzatura-sdk "${sdk[@]}"
fi

(cd "$work/release" && sha256sum -- *.tar.gz > SHA256SUMS)
mv -nT -- "$work/release" "$output"
[[ ! -e $work/release ]] || fail "output already exists"
echo "Created $output"
