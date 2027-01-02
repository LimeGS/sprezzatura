# shellcheck shell=bash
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
calibration() {
    jq -e '
        def xyz: type=="array" and length==3 and all(.[]; type=="number" and isfinite);
        def spacing: xyz and all(.[]; .>0);
        def local_path: type=="string" and startswith(env.RUN_ROOT+"/");
        if (.field|local_path) and (.mask|local_path) and (.origin_xyz_um|xyz) and (.spacing_xyz_um|spacing)
            and (if has("corrected_field") then (.corrected_field|local_path) else true end)
            and (.geometry_sheet_step|type=="number" and .>0 and isfinite)
            and (if has("ct") then (.ct|local_path) and (.ct_origin_xyz_um|xyz) and (.ct_spacing_xyz_um|spacing) else true end)
        then .field=(.corrected_field // .field)
        else error("Expected calibrated geometry and field support") end' "$RUN_ROOT/field/calibration.json"
}
inventory() (
    cd "$1" || exit 1
    local file
    for file in "${files[@]}"; do
        [[ -f $file && ! -L $file ]] || fail "Missing or linked runtime file: $file"
    done
    sha256sum -- "${files[@]}" | sha256sum | cut -d' ' -f1
)
runtime_pin() (
    local cli=$1 helper=$2 dir=${1%/*} file
    for file in "$cli" "$helper" "$dir"/sprezzatura-{native,nn,scroll-cuda,scroll-pairs,scroll-audit} "$dir"/paris4_wsm_ridge_global_cuda "$dir"/lib*.so*; do
        [[ -e $file || -L $file ]] || continue
        [[ -f $file && ! -L $file ]] || fail "Invalid runtime file: $file"
        sha256sum -- "$file"
    done | sha256sum | cut -d' ' -f1
)
setup() {
    if [[ -z ${SPREZZATURA_BIN:-} ]]; then
        local cuda=OFF tag=cpu slim=OFF key cache file nvcc_bin=nvcc sm_cap=''
        if command -v nvcc >/dev/null && command -v nvidia-smi >/dev/null &&
            nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; then
            cuda=ON
            if [[ -x /usr/local/cuda/bin/nvcc ]]; then nvcc_bin=/usr/local/cuda/bin/nvcc; fi
            sm_cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d ' .')
            tag=$("$nvcc_bin" --version | sha256sum | cut -c1-12)-sm${sm_cap:-auto}
        fi
        if [[ ${USE_CUDA_SLIM:-auto} == true ]]; then
            [[ -n ${CUDSS_ROOT:-} && -d $CUDSS_ROOT ]] || fail "Missing cuDSS: ${CUDSS_ROOT:-unset}"
            slim=ON
        elif [[ $cuda == ON && ${USE_CUDA_SLIM:-auto} == auto ]]; then
            if [[ -d /content && $EUID == 0 ]] && ! ldconfig -p 2>/dev/null | grep -q 'libcudss\.so'; then
                apt-get -qq update >/dev/null 2>&1 || true
                apt-get -qq install -y cudss-cuda-12 >/dev/null 2>&1 || true
            fi
            local cudss_dir
            for cudss_dir in "${CUDSS_ROOT:-}" /usr /usr/local/cuda /opt/cudss; do
                if [[ -n $cudss_dir && -f $cudss_dir/include/cudss.h ]]; then
                    CUDSS_ROOT=$cudss_dir
                    slim=ON
                    break
                fi
            done
        fi
        # Colab also accepts an unpacked source archive. Bind local joint builds
        # to C++/CMake sources only so prose/notebook edits do not bust binary caches.
        if [[ ${MULTI_TURN:-false} == true ]] || ! key=$(git rev-parse --short=12 HEAD 2>/dev/null); then
            key=src-$(find CMakeLists.txt engine apps/native notebooks/fixtures.cpp notebooks/*.hpp -type f -print0 |
                LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16)
        fi
        key=$key-$(uname -m)-$tag-$slim
        cache=$DRIVE_ROOT/_cache/bin/$key
        local build=$PWD/build/colab-$key trust=$PWD/build/notebooks/$key.sha256
        local pin=${SPREZZATURA_CACHE_SHA256:-}
        local files=(sprezzatura sprezzatura-native sprezzatura-nn sprezzatura-scroll-pairs sprezzatura-scroll-audit fixtures libsprezzatura.so libwf_{ct,solver,geometry,qual}.so)
        if [[ $cuda == ON ]]; then
            files+=(libwf_cuda.so libwf_surface_cuda.so sprezzatura-scroll-cuda)
        fi
        if [[ $slim == ON ]]; then files+=(libwf_cudss.so); fi
        if [[ -z $pin && -f $trust ]]; then pin=$(< "$trust"); fi
        if [[ ! -f $build/.ready ]]; then
            if [[ -d /content && $EUID == 0 ]]; then
                apt-get -qq update
                apt-get -qq install -y build-essential cmake git libssl-dev zlib1g-dev libcurl4-openssl-dev \
                    liblapack-dev libsqlite3-dev libblosc-dev libzstd-dev libpng-dev libtiff-dev jq zip
            fi
            if [[ -n $pin && -d $cache ]]; then
                [[ $(inventory "$cache") == "$pin" ]] || fail 'Untrusted Drive cache'
                mkdir "$build"
                (cd "$cache"; cp -- "${files[@]}" "$build/")
                chmod +x "$build"/{sprezzatura,sprezzatura-native,sprezzatura-nn,sprezzatura-scroll-pairs,sprezzatura-scroll-audit,fixtures}
                if [[ -f $build/sprezzatura-scroll-cuda ]]; then chmod +x "$build/sprezzatura-scroll-cuda"; fi
            else
                [[ ! -e $build ]] || fail "Remove incomplete build: $build"
                local fe_args=()
                if [[ $cuda == ON ]]; then
                    local fe_dir fe_clone=$PWD/build/cudnn-frontend
                    for fe_dir in "${CUDNN_FRONTEND_ROOT:-}" /usr/local/include /usr/include /opt/cudnn-frontend/include "$fe_clone/include"; do
                        if [[ -n $fe_dir && -f $fe_dir/cudnn_frontend.h ]]; then
                            fe_args=(-DWF_NN_CUDNN_FRONTEND="$fe_dir")
                            break
                        fi
                    done
                    if ((${#fe_args[@]} == 0)) && command -v git >/dev/null; then
                        if [[ -d $fe_clone && ! -f $fe_clone/include/cudnn_frontend.h ]]; then rm -rf "$fe_clone"; fi
                        if [[ ! -d $fe_clone ]]; then
                            git clone --depth 1 https://github.com/NVIDIA/cudnn-frontend.git "$fe_clone" >/dev/null 2>&1 || true
                        fi
                        if [[ -f $fe_clone/include/cudnn_frontend.h ]]; then
                            fe_args=(-DWF_NN_CUDNN_FRONTEND="$fe_clone/include")
                        else
                            echo "warning: cudnn-frontend unavailable; building without WF_NN_SDPA" >&2
                        fi
                    fi
                fi
                local cuda_arch_args=()
                if [[ $cuda == ON && -n $sm_cap ]]; then
                    cuda_arch_args=(-DCMAKE_CUDA_ARCHITECTURES="$sm_cap")
                fi
                cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
                    -DWF_WORKFLOW=ON -DWF_NN=ON -DWF_SCROLL=ON -DWF_CT=ON -DWF_QUAL=ON -DWF_GEOMETRY=ON -DWF_CURL=ON \
                    -DWF_CUDA="$cuda" -DWF_CUDSS="$slim" -DWF_CUDSS_ROOT="${CUDSS_ROOT:-}" \
                    "${cuda_arch_args[@]}" "${fe_args[@]}"
                cmake --build "$build" --parallel "$(nproc)"
                compile "$build" "$build/fixtures"
                local built
                built=$(inventory "$build")
                [[ -z $pin || $pin == "$built" ]] || fail 'Build differs from trusted pin'
                pin=$built
                mkdir -p "$cache"
                (cd "$build"; cp --remove-destination -- "${files[@]}" "$cache/")
            fi
        fi
        [[ $pin =~ ^[a-f0-9]{64}$ && $(inventory "$build") == "$pin" ]] || fail 'Untrusted local cache'
        for file in "$build"/lib*.so*; do
            [[ " ${files[*]} " == *" ${file##*/} "* ]] || fail 'Unexpected runtime library'
        done
        printf '%s\n' "$pin" > "$trust"
        touch "$build/.ready"
        echo "SPREZZATURA_CACHE_SHA256=$pin"
        SPREZZATURA_BIN=$build/sprezzatura
        fixture=$build/fixtures
    else
        SPREZZATURA_BIN=$(realpath -e "$SPREZZATURA_BIN")
        fixture=$PWD/build/notebooks/fixtures
        local lib=${SPREZZATURA_BIN%/*}
        if [[ ! -x $fixture || notebooks/fixtures.cpp -nt $fixture ||
              engine/include/wf/multi_turn.hpp -nt $fixture ||
              engine/include/wf/multi_turn/turn_maps.hpp -nt $fixture ||
              engine/include/wf/multi_turn/turn_cut.hpp -nt $fixture ||
              engine/include/wf/multi_turn/track_3d.hpp -nt $fixture ||
              engine/include/wf/multi_turn/paired_bands.hpp -nt $fixture ||
              engine/include/wf/multi_turn/ct_surfaces.hpp -nt $fixture ||
              engine/include/wf/multi_turn/ct_raster.hpp -nt $fixture ||
              engine/include/wf/multi_turn/hybrid.hpp -nt $fixture ||
              $lib/engine/src/workflow/libwf_workflow.a -nt $fixture ]]; then
            compile "$lib" "$fixture"
        fi
    fi
    local runtime
    runtime=$(runtime_pin "$SPREZZATURA_BIN" "$fixture")
    spz doctor
    printf '%s\n' "$SPREZZATURA_BIN" "$fixture" "$runtime" > "$state.bin"
}
compile() {
    local extra=()
    if { [[ -f $1/CMakeCache.txt ]] && grep -q '^WF_CURL:BOOL=ON$' "$1/CMakeCache.txt"; } ||
       nm -u "$1/engine/src/workflow/libwf_workflow.a" 2>/dev/null | grep -q ' curl_multi_init'; then
        extra+=(-lcurl)
    fi
    "${CXX:-c++}" -std=c++20 -O2 -Wall -Wextra -Werror -Iengine/include notebooks/fixtures.cpp \
        "$1/engine/src/workflow/libwf_workflow.a" "$1/libwf_cpu.a" \
        -lz -lcrypto -ldl -lpng -ltiff -lsqlite3 "${extra[@]}" -pthread -o "$2"
}

state=$PWD/build/notebooks/$1
case $1 in
    00-1) keys='CT_SUBPATH SCAN_FRAME CT_ORIGIN_XYZ_UM OBSERVATIONS USE_FIBRES MANIFEST_SUBPATH MANIFEST_SHA256 IMPORT_CT_SHA256 SOLVER_DEVICE MODEL_DEVICE CUDA_DEVICES FIBRE_CKPT_NAME WINDING_CKPT_NAME LEVEL_SPACING_UM FIELD_SPACING_UM SHEET_STEP TILE_NODES OVERLAP_NODES GLOBAL_SWEEPS SLAB_CELLS TARGET_LEVEL TARGET_LEVELS OFFSETS_UM INFERENCE_PRECISION INFERENCE_LAYOUT GRAD_FP32 INPAINT_PASSES USE_PROB_PEAKS SURFACE_EXTRACTOR SHEET_LOCK SURFACE_PRECISION COMPACT_WHOLE_SCROLL SUPERBAND_Z SUPERBAND_HALO DELETE_RAW_NPZ Z_BAND_PLANES Z_OVERLAP_PLANES BENCHMARK_SECONDS SPREZZATURA_FIBRES_SHA256 SPREZZATURA_WINDING_SHA256' ;;
    01-1) keys='CT_SUBPATH SCAN_FRAME CROP_LO_ZYX CROP_HI_ZYX FIBRE_CKPT_NAME VOXEL_UM TRACER PRECISION INFERENCE_LAYOUT ENGINE_MODE WINDOW BORDER BATCH SHEET_LOCK PAIR_LAGS_UM BENCHMARK_SECONDS SPREZZATURA_MODEL_DEVICE SPREZZATURA_FIBRES_SHA256' ;;
    01-2) keys='CT_SUBPATH CT_ORIGIN_XYZ_UM LEVEL_SPACING_UM FIELD_SPACING_UM WINDOW_SIZE WINDOW_STRIDE AIR_MAX CROP_LO_ZYX CROP_HI_ZYX WINDING_CKPT_NAME BATCH_WINDOWS READERS WRITERS ENGINE_MODE INFERENCE_PRECISION INFERENCE_LAYOUT GRAD_FP32 SPARSE_AIR ROBUST_SYNC PACK_COMPACT USE_PROB_PEAKS DELETE_RAW_NPZ MULTI_GPU_DEVICES BENCHMARK_SECONDS SPREZZATURA_WINDING_SHA256' ;;
    02-4) keys='FIELD_SPACING_UM GEOMETRY_SHEET_STEP CORRECTION_MODEL APPLY_CORRECTION FIT_VOXEL_UM' ;;
    02-5) keys='WINDING_HANDOFF FIBRES_HANDOFF USE_FIBRES SOLVER_MODE CUDA_DEVICES OUT_DTYPE USE_PROB_PEAKS INPAINT_PASSES SCHWARZ_SWEEPS COARSE_DS ALPHA_FIB MIN_PAIR_WEIGHT HUBER_WSM IRLS_STEPS NATIVE_CHUNK NATIVE_HALO NATIVE_SWEEPS NATIVE_PAIR_WEIGHT KEEP_SWEEPS BENCHMARK_SECONDS' ;;
    03-1) keys='FIELD_HANDOFF SCAN_FRAME CALIBRATION_JSON TARGET_LEVELS SHEET_STEP PITCH_UM OFFSETS_UM Z_BAND_PLANES Z_OVERLAP_PLANES SHEET_LOCK SURFACE_PRECISION MAX_ERROR_SHEETS MAX_STRETCH BUILD_PYRAMID BENCHMARK_SECONDS' ;;
    *) fail 'Unknown notebook' ;;
esac
if [[ $1 == 00-1 || $1 == 03-1 ]]; then
    keys="$keys MULTI_TURN TURN_START TURN_END SPIRAL_DIR TURN_H TURN_PHASE HV_HANDOFF JOINT_Z_RANGE JOINT_TILE_SIDE JOINT_CONTINUOUS LOCAL_CALIBRATION ADAPTIVE_HV BORDER_WEIGHT HV_WEIGHT GUIDE_SIGMA CUT_MODE TRACK_3D TRACK_GUARD TRACK_CT_FLOOR TRACK_RECOVER TRACK_RECOVER_LIMIT TRACK_PAIR CT_FIRST HYBRID"
    if [[ $1 == 00-1 ]]; then keys="$keys MAX_ERROR_SHEETS MAX_STRETCH"; fi
    joint_rules=$PWD/notebooks/joint_quality.jq
    source notebooks/joint.sh
fi
keys="DRIVE_ROOT SCROLL_ID SCAN_ID SYNTHETIC_SMOKE $keys"
declare -A seen=()
while IFS= read -r setting || [[ -n $setting ]]; do
    name=${setting%%=*}
    value=${setting#*=}
    [[ $setting == *=* && $name =~ ^[A-Z][A-Z_0-9]*$ ]] || fail "Invalid setting: $name"
    [[ " $keys " == *" $name "* ]] || fail "Unknown setting: $name"
    [[ ! -v seen[$name] ]] || fail "Duplicate setting: $name"
    seen[$name]=1
    if [[ $name == SPREZZATURA_* && -z $value && -n ${!name:-} ]]; then continue; fi
    export "$name=$value"
done < "$state.params"
if [[ ! -v seen[SCAN_FRAME] ]]; then SCAN_FRAME=''; seen[SCAN_FRAME]=1; fi
if [[ ! -v seen[TRACK_3D] ]]; then TRACK_3D=false; seen[TRACK_3D]=1; fi
if [[ ! -v seen[HYBRID] ]]; then HYBRID=false; seen[HYBRID]=1; fi
if [[ ! -v seen[CT_FIRST] ]]; then CT_FIRST=false; seen[CT_FIRST]=1; fi
if [[ ! -v seen[TRACK_PAIR] ]]; then TRACK_PAIR=false; seen[TRACK_PAIR]=1; fi
if [[ ! -v seen[TRACK_RECOVER_LIMIT] ]]; then TRACK_RECOVER_LIMIT=0.02; seen[TRACK_RECOVER_LIMIT]=1; fi
if [[ ! -v seen[TRACK_RECOVER] ]]; then TRACK_RECOVER=false; seen[TRACK_RECOVER]=1; fi
if [[ ! -v seen[TRACK_CT_FLOOR] ]]; then TRACK_CT_FLOOR=0; seen[TRACK_CT_FLOOR]=1; fi
if [[ ! -v seen[TRACK_GUARD] ]]; then TRACK_GUARD=true; seen[TRACK_GUARD]=1; fi
for name in $keys; do [[ -v seen[$name] ]] || fail "Missing setting: $name"; done
if [[ $1 == 00-1 || $1 == 03-1 ]]; then
    [[ $MULTI_TURN == true || $MULTI_TURN == false ]] || fail 'Invalid MULTI_TURN'
    [[ $TRACK_3D == false || ( $TRACK_3D == true && $MULTI_TURN == true ) ]] || fail 'Use TRACK_3D=true only with MULTI_TURN=true'
    [[ $TRACK_CT_FLOOR =~ ^[0-9]+([.][0-9]+)?$ ]] || fail 'Use a nonnegative TRACK_CT_FLOOR'
    [[ $HYBRID == false || ( $HYBRID == true && $MULTI_TURN == true ) ]] || fail 'Use HYBRID=true only with MULTI_TURN=true'
    [[ $CT_FIRST == false || ( $CT_FIRST == true && $MULTI_TURN == true ) ]] || fail 'Use CT_FIRST=true only with MULTI_TURN=true'
    [[ $TRACK_PAIR == true || $TRACK_PAIR == false ]] || fail 'Use a boolean TRACK_PAIR'
    [[ $TRACK_RECOVER_LIMIT == 0.02 || $TRACK_RECOVER_LIMIT == 0.06 ]] || fail 'Use TRACK_RECOVER_LIMIT of 0.02 or 0.06'
    [[ $TRACK_RECOVER == true || $TRACK_RECOVER == false ]] || fail 'Use a boolean TRACK_RECOVER'
    [[ $TRACK_GUARD == true || $TRACK_GUARD == false ]] || fail 'Use a boolean TRACK_GUARD'
    [[ $CUT_MODE == auto || $CUT_MODE == positive_x ]] || fail 'Use auto or positive_x for CUT_MODE'
fi
if [[ $1 == 04-1 ]]; then
    case $FLATTEN_METHOD in lscm|slim|spiral) ;; *) fail 'Invalid FLATTEN_METHOD' ;; esac
fi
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
export RUN_ROOT frame="${SCAN_FRAME:-$SCROLL_ID/$SCAN_ID}"
if [[ $2 == setup ]]; then
    setup
    echo "RUN_ROOT: $RUN_ROOT"
    exit 0
fi
mapfile -t bins < "$state.bin"
SPREZZATURA_BIN=${bins[0]}
fixture=${bins[1]}
runtime=$(runtime_pin "$SPREZZATURA_BIN" "$fixture")
[[ $runtime == "${bins[2]}" ]] || fail 'Runtime changed after setup'
bin=${SPREZZATURA_BIN%/*}
# shellcheck disable=SC2034
provider=$bin/sprezzatura-nn
for lib in solver ct cuda surface_cuda qual geometry cudss; do
    if [[ -f $bin/libwf_$lib.so ]]; then
        key=${lib^^}
        [[ $key != CUDSS ]] || key=SLIM
        export "WF_${key}_LIBRARY=$bin/libwf_$lib.so"
    fi
done
export WF_SURFACE_PRECISION="${SURFACE_PRECISION:-auto}"
# shellcheck disable=SC2034
device=cpu
if [[ -n ${WF_CUDA_LIBRARY:-} && -n ${CUDA_VISIBLE_DEVICES-all} ]]; then
    # shellcheck disable=SC2034
    device=cuda:0
fi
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
