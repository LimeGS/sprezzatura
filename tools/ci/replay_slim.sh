#!/usr/bin/env bash
# Explicit comparisons only. Restore the test programs, never an importable CLI.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd -P)
base=b2fd36dc8a1ecc0592647b7349c203a0ff1da8dd
cli=c03df1deaf3fe436728daadf190354bc36a50b81
mode=${1:?usage: replay_slim.sh unit|host|installed|cuda|direct|profile PYTHON [arguments]}
py=${2:?missing isolated interpreter}
shift 2
export GIT_NO_REPLACE_OBJECTS=1 GIT_NO_LAZY_FETCH=1
mkdir -p "$root/build"
work=$(mktemp -d "$root/build/slim-replay.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work"

restore() {
    local tree=$1 prefix=$2 file oid
    shift 2
    for file in "$@"; do
        oid=$(git -C "$root" rev-parse --verify "$tree:$file")
        mkdir -p "$work/$prefix${file%/*}"
        git -C "$root" cat-file blob "$oid" > "$work/$prefix$file"
        [[ $(git -C "$root" hash-object --no-filters "$work/$prefix$file") == "$oid" ]]
    done
}

restore "$base" '' tools/{,ci/}__init__.py tools/ci/check_slim_cuda.py
case $mode in
    unit)
        restore "$base" '' tests/unit/slim_cuda_check_test.py
        ln -s tests/unit/slim_cuda_check_test.py "$work/slim_cuda_check_test.py"
        "$py" -I -B -m unittest discover -s "$work" -p slim_cuda_check_test.py
        exit ;;
    host|direct|profile)
        restore "$base" '' tools/ci/{check_cudss_direct,direct_slim}.py ;;
    installed|cuda) ;;
    *) echo "unknown SLIM replay: $mode" >&2; exit 2 ;;
esac

if [[ $mode == host || $mode == profile ]]; then
    restore "$base" '' tools/ci/bench_slim_direct.py
    if [[ $mode == profile ]]; then
        "$py" -I -B "$work/tools/ci/bench_slim_direct.py" "$@"
        exit
    fi
fi

# The SciPy and CuPy comparisons must exercise this checkout's native solver.
if [[ $mode == host || $mode == direct ]]; then
    (cd "$root" && sha256sum --check --strict --status <<EOF
5049cd17b41c22314fe96cffd3604ba06e7696ff73ae5e2a047a7c59b9ecdd86  engine/backends/cuda/slim/slim_cuda.cu
1143e72ec1e22bb08f4b69d8e2ea6981928177ec3ed44eabe88f2b02acb1b484  engine/backends/cuda/slim/reduce.cu
EOF
    )
    ln -s "$root/engine" "$work/engine"
    if [[ $mode == host ]]; then
        restore "$base" '' tests/integration/cudss_direct.py
        ln -s "$root/tests/integration/cudss_host.cpp" "$work/tests/integration/cudss_host.cpp"
        "$py" -I -B "$work/tests/integration/cudss_direct.py"
        exit
    fi
fi

# The retired wheel is supplied by the operator. Its five files must match
# the CLI tree recorded in provenance/import.json at the pinned revision.
restore "$cli" components/cli/ src/winding_field/flattening/{native_charts.py,native_global.py,slim_cuda.py,slim_cuda.cu,_cudss.py}
case $mode in
    installed)
        restore "$base" '' tests/integration/installed_dependencies.py \
            tools/qualification/{__init__,golden_cpu,portable_cpu,verify_cli_import}.py \
            tools/repo/{__init__,sources}.py provenance/{sources.lock,active.lock,import}.json
        "$py" -I -B "$work/tests/integration/installed_dependencies.py" InstalledCudaAdapter ;;
    cuda)
        restore "$base" '' tests/fixtures/oracle/slim-cuda-observations.json
        "$py" -I -B "$work/tools/ci/check_slim_cuda.py" "$@" ;;
    direct)
        cmp "$work/components/cli/src/winding_field/flattening/slim_cuda.cu" \
            "$root/engine/backends/cuda/slim/slim_cuda.cu"
        restore "$base" '' tools/ci/gpu_environment.sh tools/ci/locks/{cli-cu128.txt,slim-cu128.txt,slim-cu129.toml}
        "$py" -I -B "$work/tools/ci/check_cudss_direct.py" "$@" ;;
esac
