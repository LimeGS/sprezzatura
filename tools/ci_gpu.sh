#!/usr/bin/env bash
# Limit visibility to the selected, idle physical devices for this process tree.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${2:-}" in
    false) indices=(0); options=(--single) ;;
    true)  indices=(0 1); options=() ;;
    *) echo 'Select multi_gpu explicitly with true or false' >&2; exit 1 ;;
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
exec bash tools/qualify_gpu.sh "$1" "${options[@]}"
