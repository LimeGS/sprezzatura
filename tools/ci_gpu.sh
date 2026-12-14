#!/usr/bin/env bash
# Limit visibility to the selected, idle physical devices for this process tree.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${2:-}" in
    false) indices=(0); options=(--single) ;;
    true)  indices=(0 1); options=() ;;
    *) echo 'Select multi_gpu explicitly with true or false' >&2; exit 1 ;;
esac

case "${GPU_PROFILE:-science}" in
    native)
        [[ $1 =~ ^[0-9a-f]{40}$ && $(git rev-parse HEAD) == "$1" ]]
        [[ -z $(git status --porcelain --untracked-files=all) ]]
        mkdir "${OUT:?set OUT to a fresh directory}"
        mkdir "$OUT/receipts"
        printf '%s\n' "$1" > "$OUT/receipts/revision"
        nvcc --version | tee "$OUT/receipts/compiler.txt"
        # Compile first. Check for compute clients immediately before running.
        cmake -S . -B "$OUT/build" -DWF_WORKFLOW=OFF -DWF_CUDA=ON \
          -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release
        cmake --build "$OUT/build" --target wf_solver wf_cuda device_replay --parallel 3
        ;;
    science) ;;
    *) echo 'Unknown GPU profile' >&2; exit 1 ;;
esac

visible=''
uuid_pattern='^GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12},[[:space:]]*0$'
for index in "${indices[@]}"; do
    info=$(nvidia-smi --id="$index" --query-gpu=uuid,utilization.gpu --format=csv,noheader,nounits)
    if [[ ! $info =~ $uuid_pattern ]]; then
        echo "GPU $index is active or its identity or utilization is unknown" >&2
        exit 1
    fi
    uuid=${info%%,*}
    pids=$(nvidia-smi --id="$uuid" --query-compute-apps=pid --format=csv,noheader,nounits)
    if [[ -n $pids || $uuid == "$visible" ]]; then
        echo "GPU $index has compute clients or duplicates another device" >&2
        exit 1
    fi
    visible="${visible:+$visible,}$uuid"
done
export CUDA_VISIBLE_DEVICES="$visible"
if [[ ${GPU_PROFILE:-science} == native ]]; then
    cd "$OUT/build"
    nvidia-smi --id="$visible" --query-gpu=uuid,name,driver_version,memory.free \
        --format=csv | tee ../receipts/hardware.csv
    sha256sum device_replay libwf_solver.so libwf_cuda.so > ../receipts/tools.sha256
    nvidia-smi --id="$visible" --query-gpu=timestamp,uuid,memory.used,utilization.gpu \
        --format=csv -lms 100 > ../receipts/samples.csv &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" || true' EXIT
    ./device_replay ./libwf_solver.so ./libwf_cuda.so "${#indices[@]}" | tee ../receipts/fields.jsonl
    sha256sum --check ../receipts/tools.sha256
    echo NATIVE_FIELD_PASS | tee ../receipts/result
    exit 0
fi
exec bash tools/qualify_gpu.sh "$1" "${options[@]}"
