#!/usr/bin/env bash
# Limit visibility to the selected, idle physical devices for this process tree.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
case "${2:-}" in
    false) indices=(0) ;;
    true)  indices=(0 1) ;;
    *) echo 'Select multi_gpu explicitly with true or false' >&2; exit 1 ;;
esac

select_idle_devices() {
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
}
select_idle_devices
export GPU_PROFILE=${GPU_PROFILE:-extended}
case "$GPU_PROFILE" in
    native|extended)
        [[ $1 =~ ^[0-9a-f]{40}$ && $(git rev-parse HEAD) == "$1" ]]
        [[ -z $(git status --porcelain --untracked-files=all) ]]
        mkdir "${OUT:?set OUT to a fresh directory}"
        mkdir "$OUT/receipts"
        printf '%s\n' "$1" > "$OUT/receipts/revision"
        # nvcc derives its toolkit root from argv[0]. A symlink in
        # /usr/local/bin otherwise points discovery at /usr/local.
        compiler=$(realpath -e -- "$(command -v nvcc)")
        printf '%s\n' "$compiler" | tee "$OUT/receipts/compiler.txt"
        "$compiler" --version | tee -a "$OUT/receipts/compiler.txt"
        # Compile the same field translation unit as wf_cuda. Avoid the
        # host CMake's dependency on version-specific nvcc verbose output.
        cmake -S . -B "$OUT/build" -DWF_WORKFLOW=ON -DWF_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
        targets=(wf_solver device_replay field_cells_test workflow_sweeps_test)
        if [[ $GPU_PROFILE == extended ]]; then
            targets+=(sprezzatura workflow_slim_cpu_test)
        fi
        cmake --build "$OUT/build" --target "${targets[@]}" --parallel 3
        arch_flags=()
        for uuid in ${visible//,/ }; do
            cap=$(nvidia-smi --id="$uuid" --query-gpu=compute_cap --format=csv,noheader,nounits)
            [[ $cap =~ ^[0-9]+\.[0-9]$ ]] || { echo "Unknown compute capability for $uuid" >&2; exit 1; }
            sm=${cap/./}
            "$compiler" --list-gpu-code | grep -Fx "sm_$sm" >/dev/null ||
                { echo "Toolkit does not support sm_$sm" >&2; exit 1; }
            printf '%s,%s\n' "$uuid" "$cap" >> "$OUT/receipts/architectures.csv"
            arch_flags+=("-gencode=arch=compute_$sm,code=sm_$sm")
        done
        "$compiler" -std=c++20 "${arch_flags[@]}" -O3 -DNDEBUG --fmad=false \
          -Xcompiler=-ffp-contract=off,-fno-fast-math,-fPIC --cudart=static -shared \
          -Iengine/include engine/backends/cuda/field.cu "$OUT/build/libwf_cpu.a" \
          -lcrypto -o "$OUT/build/libwf_cuda.so"
        ;;
    *) echo 'Unknown GPU profile' >&2; exit 1 ;;
esac

# Recheck after compiling. A new compute client must block execution.
selected=$visible
select_idle_devices
[[ $selected == "$visible" ]]
root=$PWD
cd "$OUT/build"
nvidia-smi --id="$visible" --query-gpu=uuid,name,driver_version,memory.free \
    --format=csv | tee ../receipts/hardware.csv
sweeps=engine/tests/workflow_sweeps_test
sha256sum device_replay field_cells_test libwf_solver.so libwf_cuda.so "$sweeps" > ../receipts/tools.sha256
stdbuf -oL nvidia-smi --id="$visible" --query-gpu=timestamp,uuid,memory.used,utilization.gpu \
    --format=csv,noheader,nounits -lms 100 > ../receipts/samples.csv &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" || true' EXIT
./device_replay ./libwf_solver.so ./libwf_cuda.so "${#indices[@]}" | tee ../receipts/fields.jsonl
# Cell rows against the host CSR residual on the first selected device.
./field_cells_test "$(realpath -e libwf_cuda.so)" 0 | tee ../receipts/cell-rows.jsonl
WF_CUDA_LIBRARY="$(realpath -e libwf_cuda.so)" "$sweeps" --devices "${#indices[@]}" \
    | tee ../receipts/sweeps.jsonl
WF_CUDA_LIBRARY="$(realpath -e libwf_cuda.so)" "$sweeps" --benchmark-devices "${#indices[@]}" \
    | tee ../receipts/benchmark.jsonl
kill "$monitor"
wait "$monitor" || [[ $? == 143 ]]
trap - EXIT
for uuid in ${visible//,/ }; do
    grep -Eq ",[[:space:]]*$uuid,[[:space:]]*[0-9]+,[[:space:]]*[0-9]+[[:space:]]*$" ../receipts/samples.csv ||
        { echo 'Missing numeric GPU telemetry' >&2; exit 1; }
done
sha256sum --check ../receipts/tools.sha256
echo NATIVE_FIELD_PASS | tee ../receipts/result
if [[ $GPU_PROFILE == extended ]]; then
    cd "$root"
    bash tools/ci/ci_accelerators.sh "${#indices[@]}"
fi
