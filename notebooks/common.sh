# Source this file from a Bash cell at the checkout root.
set -euo pipefail
umask 077
fail() { echo "$*" >&2; exit 1; }
digest() { sha256sum < "$1" | cut -d' ' -f1; }
json() { jq -ne "$@"; }
spz() { "$SPREZZATURA_BIN" "$@"; }
path() {
    local resolved
    resolved=$(realpath -m -- "$RUN_ROOT/$1")
    [[ $resolved == "$RUN_ROOT/"* ]] || fail "Select a path under RUN_ROOT: $1"
    echo "$resolved"
}
save() {
    local data
    data=$(cat)
    [[ -n $data ]] || fail "Empty request: $1"
    if [[ -e $1 ]]; then
        cmp -s "$1" - <<< "$data" || fail "Input changed at $1. Start a new run."
    else
        (set -C; echo "$data" > "$1")
    fi
}
tile() (
    mkdir "tile-$1"
    cd "tile-$1"
    "$fixture" winding "$1"
    zip -q "../tile_$1.npz" ./*.npy
)
demo() {
    spz demo --output demo_scan
    export ct="$PWD/demo_scan/ct.npy" field="$PWD/demo_scan/run/field/data/field.npy"
    export mask="$PWD/demo_scan/run/field/data/observed.npy" uv="$PWD/demo_scan/run/flatten/data/uv.obj"
    export spacing='[1.5,2.75,3.75]' frame=synthetic/planar
}
setup() {
    if [[ -z ${SPREZZATURA_BIN:-} ]]; then
        local cuda=OFF tag=cpu slim=OFF key cache
        if command -v nvcc >/dev/null && command -v nvidia-smi >/dev/null &&
            nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; then
            cuda=ON
            tag=$(nvcc --version | sha256sum | cut -c1-12)
        fi
        if [[ ${USE_CUDA_SLIM:-false} == true ]]; then
            [[ -d $CUDSS_ROOT ]] || fail "Missing cuDSS: $CUDSS_ROOT"
            slim=ON
        fi
        key=$(git rev-parse --short=12 HEAD)-$(uname -m)-$tag-$slim
        cache=$DRIVE_ROOT/_cache/bin/$key
        local build=$PWD/build/colab-$key
        if [[ ! -f $build/.ready ]]; then
            if [[ -d /content && $EUID == 0 ]]; then
                apt-get -qq update
                apt-get -qq install -y build-essential cmake libssl-dev zlib1g-dev libcurl4-openssl-dev \
                    liblapack-dev libsqlite3-dev libblosc-dev libzstd-dev libpng-dev libtiff-dev jq zip
            fi
            if [[ -f $cache/SHA256SUMS ]]; then
                mkdir -p "$build"
                cp "$cache"/* "$build/"
                (cd "$build"; sha256sum -c SHA256SUMS; chmod +x sprezzatura* fixtures)
            else
                cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
                    -DWF_WORKFLOW=ON -DWF_NN=ON -DWF_CT=ON -DWF_QUAL=ON -DWF_GEOMETRY=ON -DWF_CURL=ON \
                    -DWF_CUDA="$cuda" -DWF_CUDSS="$slim" -DWF_CUDSS_ROOT="${CUDSS_ROOT:-}"
                cmake --build "$build" --parallel "$(nproc)"
                compile "$build" "$build/fixtures"
                mkdir -p "$cache"
                cp "$build"/{sprezzatura,sprezzatura-native,sprezzatura-nn,fixtures,*.so} "$cache/"
                (cd "$cache"; sha256sum sprezzatura* fixtures ./*.so > SHA256SUMS.tmp; mv SHA256SUMS.tmp SHA256SUMS)
            fi
            touch "$build/.ready"
        fi
        SPREZZATURA_BIN=$build/sprezzatura
        fixture=$build/fixtures
    else
        SPREZZATURA_BIN=$(realpath -e "$SPREZZATURA_BIN")
        fixture=$PWD/build/notebooks/fixtures
        local lib=${SPREZZATURA_BIN%/*}
        if [[ ! -x $fixture || notebooks/fixtures.cpp -nt $fixture ||
              $lib/engine/src/workflow/libwf_workflow.a -nt $fixture ]]; then
            compile "$lib" "$fixture"
        fi
    fi
    spz doctor
    printf '%s\n' "$SPREZZATURA_BIN" "$fixture" > "$state.bin"
}
compile() {
    "${CXX:-c++}" -std=c++20 -Wall -Wextra -Werror -Iengine/include notebooks/fixtures.cpp \
        "$1/engine/src/workflow/libwf_workflow.a" "$1/libwf_cpu.a" \
        -lz -lcrypto -ldl -lpng -ltiff -lsqlite3 -pthread -o "$2"
}

state=$PWD/build/notebooks/$1
declare -A seen=()
while IFS= read -r setting; do
    name=${setting%%=*}
    value=${setting#*=}
    [[ $setting == *=* && $name =~ ^[A-Z][A-Z_0-9]*$ ]] || fail "Invalid setting: $name"
    [[ ! -v seen[$name] ]] || fail "Duplicate setting: $name"
    seen[$name]=1
    if [[ $name == SPREZZATURA_* && -z $value && -n ${!name:-} ]]; then continue; fi
    export "$name=$value"
done < "$state.params"
[[ $SYNTHETIC_SMOKE == true || $SYNTHETIC_SMOKE == false ]] || fail 'Use true or false'
if [[ $DRIVE_ROOT == /content/drive/* && ! -d /content/drive/MyDrive ]]; then
    [[ ! -d /content ]] || fail 'Mount Drive from the Colab Files pane first'
    DRIVE_ROOT=$PWD/build/notebooks/runs
fi
for id in "$SCROLL_ID" "$SCAN_ID"; do
    [[ $id =~ ^[A-Za-z0-9_-][A-Za-z0-9_.-]*$ ]] || fail "Invalid ID: $id"
done
mkdir -p "$DRIVE_ROOT/$SCROLL_ID/$SCAN_ID"/{ct,models,fibres,winding_plan,field,surfaces,flattening,exports}
RUN_ROOT=$(realpath -e "$DRIVE_ROOT/$SCROLL_ID/$SCAN_ID")
export RUN_ROOT frame="$SCROLL_ID/$SCAN_ID"
if [[ $2 == setup ]]; then
    setup
    echo "RUN_ROOT: $RUN_ROOT"
    exit 0
fi
mapfile -t bins < "$state.bin"
SPREZZATURA_BIN=${bins[0]}
fixture=${bins[1]}
bin=${SPREZZATURA_BIN%/*}
provider=$bin/sprezzatura-nn
export PATH="$bin:$PATH"
for lib in solver ct cuda qual geometry cudss; do
    if [[ -f $bin/libwf_$lib.so ]]; then
        key=${lib^^}
        [[ $key != CUDSS ]] || key=SLIM
        export "WF_${key}_LIBRARY=$bin/libwf_$lib.so"
    fi
done
device=cpu
if [[ -n ${WF_CUDA_LIBRARY:-} && -n ${CUDA_VISIBLE_DEVICES-all} ]]; then device=cuda:0; fi
if [[ $2 == continue ]]; then
    work=$(realpath -e -- "$(< "$state.work")")
    [[ $work == "$RUN_ROOT/"* ]] || fail 'Workspace changed. Run Step 3 first.'
else
    rm -f "$state.work"
    prefix=$(path "$2")
    i=0
    while :; do
        printf -v work '%s-%03d' "$prefix" "$i"
        if mkdir "$work" 2>/dev/null; then break; fi
        [[ -d $work ]] || fail "Cannot create $work"
        i=$((i+1))
    done
    echo "$work" > "$state.work"
fi
export work
cd "$work"
echo "$work"
