#!/usr/bin/env bash
# Optional parity checks on the reserved runner. Keep all wheels out of the native package.
set -euo pipefail
cd "$(dirname "$0")/../.."
locks=tools/ci/locks
wheel_list() {
    # Preserve the platform hashes from the two imported CUDA 12.8 locks.
    awk '
        /^[^[:space:]#]/ {
            use = /^(numpy|scipy|triton|torch|typing-extensions|setuptools|filelock|fsspec|packaging|jinja2|markupsafe|mpmath|networkx|sympy|cuda-bindings|cuda-pathfinder|cuda-toolkit)==/ || /^nvidia-[a-z0-9-]+==/
        }
        use && (/^[^[:space:]#]/ || /^ +--hash=/) { print }
    ' "$locks/cli-cu128.txt" "$locks/slim-cu128.txt"
}
if [[ ${1:-} == --pins ]]; then wheel_list; exit; fi
[[ ${1:-} == 1 || ${1:-} == 2 ]]
[[ ${GPU_PROFILE:-} == extended && -n ${CUDA_VISIBLE_DEVICES:-} ]]
[[ $OUT == "$RUNNER_TEMP"/gpu-* && -d $OUT/receipts ]]
[[ $(<"$OUT/receipts/result") == NATIVE_FIELD_PASS ]]
count=$1
build=$OUT/build
logs=$OUT/receipts
export WF_SOLVER_LIBRARY="$build/libwf_solver.so" WF_CUDA_LIBRARY="$build/libwf_cuda.so"
export TRITON_CACHE_DIR="$OUT/triton" PYTHONDONTWRITEBYTECODE=1
unset TRITON_INTERPRET PYTHONHOME PYTHONPATH PYTHONPYCACHEPREFIX
run_check() {
    local name=$1
    shift
    if "$@" 2>&1 | tee "$logs/$name.log"; then
        echo "$name PASS" | tee -a "$logs/checks.txt"
    else
        echo "$name FAIL" | tee -a "$logs/checks.txt"
        failed=1
    fi
}
failed=0
run_check native-e2e bash tests/scripts/native-gpu.sh --build "$build" --output "$OUT/pipeline"
run_check real-crop bash tests/scripts/native-real-crop.sh "$build" "$OUT/crop" "$count"

# Install test-only reference oracles in the fresh runner-guard environment.
py="$RUNNER_TEMP/ci-python/bin/python"
uv="$RUNNER_TEMP/bootstrap/bin/uv"
if [[ ! -x $uv ]]; then uv=$(command -v uv); fi
if [[ ! -x $py ]]; then
    "$uv" venv --python 3.12 "$RUNNER_TEMP/ci-python"
fi
wheel_list > "$OUT/accelerators.txt"
"$uv" pip install --python "$py" --no-deps --only-binary :all: --require-hashes \
    --torch-backend cu128 -r "$OUT/accelerators.txt"
"$uv" pip install --python "$py" --only-binary :all: pytest==8.4.2
"$uv" pip freeze --python "$py" > "$logs/versions.txt"
PYTHON="$py" bash tools/repo/sources.sh --prepare-core
export PYTHONPATH="$PWD/components/core/src:$PWD/python/sprezzatura/src"
for ((i=0;i<count;i++)); do
    run_check "oracle-$i" "$py" python/sprezzatura/tests/cuda_field.py "$WF_CUDA_LIBRARY" --device "$i"
done

# cuDSS and PyTorch must not load the host's CUDA 13 runtime into this process.
prefix=$("$py" -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia
libraries=("$prefix"/*/lib)
export LD_LIBRARY_PATH="$(IFS=:; echo "${libraries[*]}")"
run_check slim bash tools/ci/ci_slim.sh "$build" "$prefix"
profile_slim() {
    local plugin="$build/libwf_cudss.so" digest
    digest=$(sha256sum <"$plugin") || return 1
    bash tools/ci/build_slim_checks.sh "$build/slim" || return 1
    bash tools/ci/slim_profiles.sh "$build/slim/slim-check" "$py" \
        --candidate "$plugin" --candidate-sha256 "${digest%% *}"
}
run_check slim-profile profile_slim

# Fail before running the imported tests if Triton would use its CPU interpreter.
"$py" -I - "$count" <<'PY'
import sys
import torch
import triton
if torch.version.cuda != "12.8" or torch.cuda.device_count() != int(sys.argv[1]):
    raise SystemExit("CUDA version or device count mismatch")
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
    torch.ones(1, device=f"cuda:{i}").cpu()
print("Triton", triton.__version__)
PY
run_check triton env TRITON_INTERPRET=0 "$py" -m pytest -q -p no:cacheprovider components/core/tests/test_field_kernels.py
if [[ $count == 2 ]]; then
    run_check multi-sdk "$py" python/sprezzatura/tests/cuda_multi_field.py "$WF_CUDA_LIBRARY"
fi
run_check core-integrity env PYTHON="$py" bash tools/repo/sources.sh --check-core
exit "$failed"
