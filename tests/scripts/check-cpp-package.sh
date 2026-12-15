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
for archive in cpp-source cli sdk cpp; do
    tar -xzf "dist/sprezzatura-$archive.tar.gz"
done
[[ -z $(find sprezzatura-* \( -name '*.py' -o -name '*.pyc' -o -name '*.ipynb' -o -name 'libpython*' \) -print -quit) ]]
[[ ! -e sprezzatura-cli/lib && ! -e sprezzatura-cli/include && ! -e sprezzatura-sdk/bin ]]
cmp sprezzatura-cli/bin/sprezzatura sprezzatura-cpp/bin/sprezzatura
if grep -Fxq 'WF_NN:BOOL=ON' "$build/CMakeCache.txt"; then
    cmp sprezzatura-cli/bin/sprezzatura-nn sprezzatura-cpp/bin/sprezzatura-nn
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
    "$python" -B -P -S "$root/tests/integration/workflow_sdk.py" "$work/binding"
