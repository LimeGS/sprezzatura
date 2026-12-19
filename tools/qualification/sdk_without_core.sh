#!/usr/bin/env bash
# Exercise the installed arrays SDK in a fresh environment with NumPy only.
set -euo pipefail
if [[ $# != 5 ]]; then
    echo "usage: bash tools/qualification/sdk_without_core.sh DISTRIBUTIONS SOLVER_LIBRARY SDK_LIBRARY PYTHON SCIENCE_PYTHON" >&2
    exit 2
fi
dist=$(realpath -e -- "$1")
solver=$(realpath -e -- "$2")
sdk_library=$(realpath -e -- "$3")
python=$4
science=$5
[[ $python == /* && -x $python && $science == /* && -x $science ]] ||
    { echo "require executable absolute PYTHON and SCIENCE_PYTHON paths" >&2; exit 2; }
cd -P -- "$(dirname "$0")/../.."
root=$PWD
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
work=$(realpath -e -- "$work")
[[ $work != "$root/"* ]] || { echo "select a temporary directory outside the checkout" >&2; exit 1; }
target=$work/sdk-arrays
"$science" -I -B -m venv --without-pip --symlinks "$target"
site=$("$science" -I -B -c 'import pathlib, numpy; print(pathlib.Path(numpy.__file__).resolve().parent.parent)')
target_site=$("$target/bin/python" -I -B -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
found=0
for entry in "$site"/numpy "$site"/numpy.libs "$site"/numpy-*.dist-info; do
    [[ -e $entry ]] || continue
    ln -s "$entry" "$target_site/$(basename "$entry")"
    [[ $entry == "$site/numpy" ]] && found=1
done
[[ $found == 1 ]] || { echo "NumPy is required in SCIENCE_PYTHON" >&2; exit 1; }
(
    cd "$dist"
    env -i PATH=/bin:/usr/bin HOME="$work" TMPDIR="$work" PIP_CONFIG_FILE=/dev/null \
        "$python" -I -B -m pip --isolated --python "$target/bin/python" install \
        --disable-pip-version-check --no-cache-dir --no-index --no-deps --no-compile \
        --require-hashes -r science.txt >&2
)
env -i PATH="$target/bin:/usr/bin:/bin" HOME="$work" TMPDIR="$work" \
    PYTHONDONTWRITEBYTECODE=1 WF_SOLVER_LIBRARY="$solver" SPREZZATURA_LIBRARY="$sdk_library" \
    "$target/bin/python" -I -B "$root/python/sprezzatura/tests/sdk_without_core.py"
