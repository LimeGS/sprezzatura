#!/usr/bin/env bash
# OPS-093. Test only the extracted package, independent of the build prefix.
set -euo pipefail
unset TAR_OPTIONS GZIP LD_LIBRARY_PATH LD_PRELOAD
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
build=$(realpath -e -- "${1:?expected a CMake build}")
python=${2:?expected a Python interpreter}
work=$(mktemp -d "$build/package-test.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
cd "$work"
bash "$root/tools/packaging/package-cpp.sh" --build "$build" --output dist
(cd dist && sha256sum -c SHA256SUMS)
for archive in cpp-source cli sdk cpp solver reconstruction; do
    tar -xzf "dist/sprezzatura-$archive.tar.gz"
done
for feature in NN CUDA CUDSS; do
    archive="dist/sprezzatura-${feature,,}.tar.gz"
    if grep -Fxq "$feature=1" "$build/cpp-components.txt"; then
        tar -xzf "$archive"
    else
        grep -Fxq "$feature=0" "$build/cpp-components.txt"
        [[ ! -e $archive ]]
    fi
done
[[ -z $(find sprezzatura-* \( -name '*.py' -o -name '*.pyc' -o -name '*.ipynb' -o -name 'libpython*' \) -print -quit) ]]
[[ ! -e sprezzatura-cli/lib && ! -e sprezzatura-cli/include && ! -e sprezzatura-sdk/bin ]]
cmp sprezzatura-cli/bin/sprezzatura sprezzatura-cpp/bin/sprezzatura
cmp sprezzatura-reconstruction/bin/sprezzatura sprezzatura-cli/bin/sprezzatura
[[ ! -e sprezzatura-reconstruction/bin/sprezzatura-nn && ! -e sprezzatura-reconstruction/lib ]]
[[ ! -e sprezzatura-solver/bin/sprezzatura && ! -e sprezzatura-solver/lib ]]
for plugin in cuda cudss; do
    if [[ -d sprezzatura-$plugin ]]; then
        [[ ! -e sprezzatura-$plugin/bin ]]
        symbols=(wf_slim_solve_v1)
        if [[ $plugin == cuda ]]; then
            symbols=(wf_cuda_get_identity_v1 wf_field_solve{,_fp32,_cells,_cells_fp32,_replay}_v1)
        fi
        nm -D --defined-only "sprezzatura-$plugin/lib/libwf_$plugin.so" > "$plugin.symbols"
        for symbol in "${symbols[@]}"; do
            grep -E " T $symbol$" "$plugin.symbols"
        done
    fi
done
bash "$root/tests/scripts/native-isolation.sh" "$work/sprezzatura-reconstruction/bin/sprezzatura" "$work"
solver=$work/sprezzatura-solver/bin/sprezzatura-native
rows=$root/tests/fixtures/oracle/coupled.rows
env -i PATH=/nonexistent "$solver" solve "$rows" started 1 | grep -F '"converged":false'
env -i PATH=/nonexistent "$solver" resume "$rows" started 80 > resumed.json
env -i PATH=/nonexistent "$solver" solve "$rows" continuous 81 > continuous.json
grep -F '"converged":true' resumed.json
cmp resumed.json continuous.json
env -i PATH=/nonexistent "$solver" verify "$rows" started
if [[ -d sprezzatura-nn ]]; then
    cmp sprezzatura-cli/bin/sprezzatura-nn sprezzatura-cpp/bin/sprezzatura-nn
    cmp sprezzatura-nn/bin/sprezzatura-nn sprezzatura-cli/bin/sprezzatura-nn
    [[ ! -e sprezzatura-nn/bin/sprezzatura && ! -e sprezzatura-nn/lib ]]
    env -i PATH=/nonexistent "$work/sprezzatura-cli/bin/sprezzatura-nn" selftest cpu fp32 first
fi
for dir in lib include share; do
    diff -r "sprezzatura-sdk/$dir" "sprezzatura-cpp/$dir"
done

# Configure directly from the extracted source tree without Python discovery.
cmake -S sprezzatura-cpp-source -B source-check -DWF_WORKFLOW=ON \
    -DBUILD_TESTING=ON -DCMAKE_DISABLE_FIND_PACKAGE_Python3=ON
env -i PATH=/nonexistent "$work/sprezzatura-cli/bin/sprezzatura" doctor
sdk=$work/sprezzatura-sdk
library=$sdk/lib/libsprezzatura.so
digest=$(sha256sum < "$library")
cmake -S "$root/tests/fixtures/sdk-consumer" -B consumer -DSZ_SDK_PREFIX="$sdk"
cmake --build consumer --parallel 1
env -i PATH=/nonexistent "$work/consumer/consumer" "${digest%% *}" "$sdk/share/sprezzatura/catalogue.json"

# Keep the binding test in the checkout. Neither native package supplies Python.
env -i PATH=/nonexistent SPREZZATURA_LIBRARY="$library" PYTHONPATH="$root/python/sprezzatura/src" \
    "$python" -B -P -S "$root/python/sprezzatura/tests/workflow_sdk.py" "$work/binding"
env -i PATH=/nonexistent WF_SOLVER_LIBRARY="$library" PYTHONPATH="$root/python/sprezzatura/src" \
    "$python" -B -P -S "$root/python/sprezzatura/tests/solver_binding.py" -k coarse

if [[ -d sprezzatura-nn ]]; then
    driver="$root/tests/integration/native_inference_chain.py"
    if [[ $(uname -s) == Linux ]]; then driver="$root/tests/scripts/offline-inference.py"; fi
    env -i PATH=/nonexistent "$python" -IS "$driver" \
        "$work/sprezzatura-cli/bin/sprezzatura" > combined.json
    env -i PATH=/nonexistent "$python" -IS "$root/tests/integration/native_inference_chain.py" \
        "$work/sprezzatura-reconstruction/bin/sprezzatura" \
        --provider "$work/sprezzatura-nn/bin/sprezzatura-nn" > separate.json
    cmp combined.json separate.json
    cat combined.json
fi

if getconf GNU_LIBC_VERSION >/dev/null 2>&1; then
    "$python" -IS "$root/tools/qualification/native_profiles.py" "$work"
else
    echo "Loader trace unavailable outside glibc" >&2
fi
