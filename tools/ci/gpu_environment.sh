#!/usr/bin/env bash
# Read interpreter and PyTorch facts from the selected installation. Never install or repair it.
set -euo pipefail
shopt -s inherit_errexit
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
locks=$root/tools/ci/locks

fail() { echo "$*" >&2; exit 1; }

gpu_pins() {
    local py=$1 cuda=$2 rows line name
    local -A seen=()
    # Keep the required inventory independent of both lock files.
    local required=(
        cupy-cuda12x nvidia-cudss-cu12 nvidia-cublas-cu12 nvidia-cuda-nvrtc-cu12
        nvidia-cuda-runtime-cu12 nvidia-cuda-nvcc-cu12
    )
    case $cuda in
        12.9)
            rows=$("$py" -I -c 'import sys,tomllib; print(*map(ascii, tomllib.load(sys.stdin.buffer)["cuda-slim"]), sep="\n")' \
                < "$locks/slim-cu129.toml") ;;
        12.8)
            required+=(
                torch torchvision triton fastrlock cuda-bindings cuda-pathfinder cuda-toolkit
                nvidia-cuda-cupti-cu12 nvidia-cudnn-cu12 nvidia-cufft-cu12 nvidia-cufile-cu12
                nvidia-curand-cu12 nvidia-cusolver-cu12 nvidia-cusparse-cu12 nvidia-cusparselt-cu12
                nvidia-nccl-cu12 nvidia-nvjitlink-cu12 nvidia-nvshmem-cu12 nvidia-nvtx-cu12
            )
            rows=$(sed -nE '/^(torch|triton|cuda-|nvidia-|cupy-|fastrlock)/{s/\x00/!/g;s/ \\$//;p;}' \
                "$locks/cli-cu128.txt" "$locks/slim-cu128.txt") ;;
        *) fail "Unsupported PyTorch CUDA runtime: $cuda" ;;
    esac
    while IFS= read -r line; do
        if [[ $cuda == 12.9 ]]; then
            [[ $line == \'*\' ]] || fail "Invalid CUDA $cuda pin: $line"
            line=${line:1:-1}
        fi
        [[ $line =~ ^([a-z0-9-]+)==([0-9][a-zA-Z0-9_.+-]*)$ ]] ||
            fail "Invalid CUDA $cuda pin: $line"
        name=${BASH_REMATCH[1]}
        [[ ! ${seen[$name]+present} ]] || fail "Invalid CUDA $cuda pin: $line"
        seen[$name]=1
        printf '%s\n' "$line"
    done <<< "$rows"
    for name in "${required[@]}"; do
        [[ ${seen[$name]+present} ]] || fail "Incomplete CUDA $cuda profile: $name"
    done
}

verify() {
    local py=$1 cuda=$2 pins versions i
    local -a expected installed
    pins=$(gpu_pins "$py" "$cuda")
    mapfile -t expected <<< "$pins"
    versions=$("$py" -I -c 'import sys,importlib.metadata as m; print(*map(ascii, map(m.version, sys.argv[1:])), sep="\n")' \
        "${expected[@]%%==*}")
    mapfile -t installed <<< "$versions"
    [[ ${#expected[@]} == "${#installed[@]}" ]] || fail "Invalid installed CUDA inventory"
    for i in "${!expected[@]}"; do
        [[ ${installed[i]} == "'${expected[i]#*==}'" ]] ||
            fail "Installed CUDA package differs from ${expected[i]}"
    done
}

architectures() {
    local py=$1 devices=$2 status caps cap
    [[ $devices =~ ^[12]$ ]] || fail "Require 1 or 2 usable CUDA devices"
    status=$("$py" -I -c 'import torch; print(torch.cuda.is_available(), torch.cuda.device_count())')
    [[ $status =~ ^True\ ([0-9]+)$ ]] && ((BASH_REMATCH[1] >= devices)) ||
        fail "Require $devices usable CUDA device(s)"
    if [[ $devices == 2 ]]; then
        "$py" -I -B "$root/python/sprezzatura/tests/gpu_probe.py" inventory
    fi
    caps=$("$py" -I -c 'import sys,torch; [print(*torch.cuda.get_device_capability(i)) for i in range(int(sys.argv[1]))]' "$devices")
    [[ $(wc -l <<< "$caps") == "$devices" ]] || fail "Invalid CUDA inventory"
    while IFS= read -r cap; do
        [[ $cap =~ ^[0-9]+\ [0-9]+$ ]] || fail "Invalid CUDA capability: $cap"
    done <<< "$caps"
    LC_ALL=C sort -u -k1,1n -k2,2n <<< "$caps" | tr -d ' ' | paste -sd ';'
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    py=${1:?science interpreter}
    if [[ $# == 3 && $2 == --verify ]]; then
        verify "$py" "$3"
        exit
    fi
    [[ $# == 2 || ( $# == 4 && $3 == --devices && $4 =~ ^[12]$ ) ]] ||
        fail "Usage: gpu_environment.sh PYTHON OUT [--devices 1|2]"
    identity=$("$py" -I -c 'import sys; print(*sys.version_info[:2]); print(sys.prefix); print(sys.base_prefix)')
    mapfile -t fields <<< "$identity"
    [[ ${#fields[@]} == 3 && ${fields[0]} == '3 12' && ${fields[1]} != "${fields[2]}" ]] ||
        fail "Require an isolated Python 3.12 environment"
    for path in "${fields[1]}" "$2"; do
        resolved=$(realpath -m -- "$path")
        [[ $resolved != "$root" && $resolved != "$root"/* ]] ||
            fail "Keep SCIENCE_PYTHON and OUT outside the checkout"
    done
    cuda=$("$py" -I -c 'import torch; print(torch.version.cuda)')
    verify "$py" "$cuda"
    echo "Verified GPU package versions for PyTorch CUDA $cuda" >&2
    if [[ $# == 4 ]]; then
        cgroup=${SPREZZATURA_CGROUP_ROOT:-/sys/fs/cgroup}
        limit=$(cat "$cgroup/memory.max" 2>/dev/null) ||
            fail "Require a readable memory cgroup with headroom"
        used=$(cat "$cgroup/memory.current" 2>/dev/null) ||
            fail "Require a readable memory cgroup with headroom"
        if [[ $limit != max ]]; then
            [[ $limit =~ ^[0-9]+$ && $used =~ ^[0-9]+$ && $used -lt $limit ]] ||
                fail "Require a readable memory cgroup with headroom"
        fi
        for program in cmake make "${CXX-c++}" "${CUDACXX-nvcc}"; do
            type -P -- "$program" >/dev/null || fail "Missing $program"
        done
        if [[ $4 == 2 ]]; then
            type -P nvidia-smi >/dev/null || fail "Missing nvidia-smi for the two-device comparison"
        fi
        architectures "$py" "$4"
    fi
fi
