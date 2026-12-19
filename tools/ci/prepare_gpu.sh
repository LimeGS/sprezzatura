#!/usr/bin/env bash
# Prepare a new, private cu128 environment. Never update an existing install.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
if [[ $# != 2 || ! $1 =~ ^[0-9a-f]{40}$ || $1 != "$(git rev-parse HEAD)" ||
      -n "$(git status --porcelain)" ]]; then
    echo "Usage: bash tools/ci/prepare_gpu.sh REVIEWED_SHA NEW_ABSOLUTE_DIRECTORY (clean checkout)" >&2
    exit 1
fi
if [[ ! $2 =~ ^/[a-zA-Z0-9_./+-]+$ || -e $2 || -L $2 ||
      "$(realpath -m -- "$2")" != "$2" || $2 == "$(pwd -P)"/* ]]; then
    echo "Choose a new canonical path outside the checkout, without spaces or symlinks" >&2
    exit 1
fi
work=$2
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV UV_PROJECT_ENVIRONMENT WINDING_SLIM_BACKEND
for program in uv cmake make "${CXX:-c++}" "${CUDACXX:-nvcc}"; do
    command -v "$program" >/dev/null || { echo "Missing $program" >&2; exit 1; }
done
if [[ -e /opt/vc3d/AppRun ]]; then
    echo 'Use a host without the historical launcher' >&2
    exit 1
fi

# Parse the final revision check before starting long operations.
prepare_candidate() {
    # Fail on missing CUDA compiler, OpenSSL or memory controller before the large sync.
    mkdir -- "$work"
    cmake -S . -B "$work/probe" -DWF_CUDA=ON -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
    cgroup=${SPREZZATURA_CGROUP_ROOT:-/sys/fs/cgroup}
    limit=$(cat "$cgroup/memory.max") || exit 1
    used=$(cat "$cgroup/memory.current") || exit 1
    if [[ $limit != max ]]; then
        [[ $limit =~ ^[0-9]+$ && $used =~ ^[0-9]+$ ]] || {
            echo 'Unreadable cgroup memory limit' >&2
            exit 1
        }
        (( used < limit )) || { echo 'No cgroup memory headroom' >&2; exit 1; }
    fi
    uv venv --python 3.12.12 "$work/builder"
    builder="$work/builder/bin/python"
    uv pip install --python "$builder" setuptools==84.2.1 wheel==0.48.0 build==1.6.1
    mkdir "$work/sdk-src"
    git archive HEAD:python/sprezzatura | tar -xf - -C "$work/sdk-src"
    "$builder" -I -m build --wheel --no-isolation -o "$work/sdk" "$work/sdk-src"

    # The SDK uses the pinned CUDA profile.
    uv venv --python 3.12.12 "$work/science"
    py="$work/science/bin/python"
    locks=tools/ci/locks
    export CMAKE_ARGS=-DVC_READER_ENABLE_CUDA=OFF CMAKE_BUILD_PARALLEL_LEVEL=2
    uv pip sync --python "$py" --require-hashes --torch-backend cu128 \
        --build-constraints "$locks/build-constraints.txt" "$locks/slim-cu128.txt" "$locks/cli-cu128.txt"
    uv pip install --python "$py" --offline --no-index --no-deps "$work/sdk/"*.whl
    uv pip install --python "$py" pytest==8.4.2 build==1.6.1
    uv pip check --python "$py"
    PYTHON="$py" bash tools/qualification/installed_identity.sh --root "$PWD" > "$work/installed.json"
    bash tools/ci/gpu_environment.sh "$py" "$work/results"
    if [[ $1 != "$(git rev-parse HEAD)" || -n "$(git status --porcelain)" ]]; then
        echo "Checkout changed during preparation" >&2
        exit 1
    fi
    printf '%s\n' "$1" > "$work/REVISION"
    echo 'Prepared the GPU packages. Hardware execution is pending.'
    echo 'Use the default for two GPUs. Append --single to test only one GPU.'
    printf 'Reviewed commit %s\nSCIENCE_PYTHON=%s OUT=%s/results bash tools/ci/qualify_gpu.sh %s\n' "$1" "$py" "$work" "$1"
}
prepare_candidate "$1"
