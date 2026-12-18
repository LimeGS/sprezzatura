#!/usr/bin/env bash
# Exercise one pinned historical Core artifact in a fresh environment.
set -euo pipefail
shopt -s nullglob dotglob
[[ $# == 3 && ( $1 == wheel || $1 == sdist ) ]] ||
    { echo "Usage: bash $0 wheel|sdist DISTRIBUTIONS BINARY" >&2; exit 2; }
root=$(cd "$(dirname "$0")/../.." && pwd -P)
py=$(command -v "${PYTHON:-python3}")
if [[ $py != /* ]]; then py=$PWD/$py; fi
dist=$(realpath -e -- "$2")
binary=$(realpath -e -- "$3")
checker=${binary%/*}/native_certificate
[[ -x $binary && -x $checker && ! -L $dist/core ]]
if [[ $1 == wheel ]]; then files=("$dist/core/"*.whl); else files=("$dist/core/"*.tar.gz); fi
[[ ${#files[@]} == 1 && -f ${files[0]} && ! -L ${files[0]} ]] ||
    { echo "expected one regular Core $1" >&2; exit 1; }
name=${files[0]##*/}
[[ $name =~ ^[a-zA-Z0-9_.+-]+$ ]]
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
work=$(realpath -e -- "$work")
[[ $work != "$root/"* ]] || { echo "select a temporary directory outside the checkout" >&2; exit 1; }
cd "$root"
head=$(git rev-parse HEAD)
tree=$(bash tools/repo/sources.sh --core-tree "$head")
# Install the same bytes that passed verification, even if the input directory changes.
cp -- "${files[0]}" "$work/$name"
sha=$(sha256sum < "$work/$name")
# Rebuilding one object must preserve every event, including keys jq would otherwise overwrite.
jq --stream -es --arg name "$name" --arg sha "${sha%% *}" --arg tree "$tree" \
    'fromstream(.[]) as $index | . == [$index | tostream] and
     $index.core.source_tree == $tree and $index.core.artifacts[$name].sha256 == $sha' \
    "$dist/packages.json" >/dev/null || { echo "Core distribution checksum or tree mismatch" >&2; exit 1; }
bash tools/repo/sources.sh --prepare-core
cd "$work"
"$py" -I -B -m venv "$work/env"
python=$work/env/bin/python
"$python" -I -m pip install --no-cache-dir "$work/$name"
bash "$root/tools/repo/sources.sh" --check-core
"$python" -I -B "$root/components/core/tools/smoke_installed_certification.py"
"$checker" "$binary" --historical-core "$work/env"
bash "$root/tools/repo/sources.sh" --check-core
[[ $(git -C "$root" rev-parse HEAD) == "$head" ]]
