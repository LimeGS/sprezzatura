#!/usr/bin/env bash
set -euo pipefail
source tests/unit/ci_test_helpers.sh
runner=tools/oracles/fibre.sh
mock probe <<'SH'
[[ $# == 3 && $1 == -IB && $3 == 'test worker' && -z $CUDA_VISIBLE_DEVICES ]]
git cat-file blob c5ec3d119280508e00774d982c7fabbbadad0b45:tests/integration/pinned_fibre_oracle.py | cmp - "$2"
git cat-file -e 687bfcb71b727a7bbeebcb068a753fac7977725f:_vendor/qual_model.py
echo "$2"
exit 7
SH
expect 7 '' bash "$runner" probe 'test worker'
[[ ! -e $(<"$work/stdout") ]]
mkdir -p "$work/checkout/tools/oracles"
git init -q "$work/checkout"
cp "$runner" "$work/checkout/$runner"
expect 128 '' bash "$work/checkout/$runner" probe worker

# Exercise the pinned ramp export without launching the historical interpreter.
export REAL_GIT=$(command -v git) CORE_PYTHON=probe
mock git <<'SH'
case "$*" in
    '-C fixture rev-parse HEAD^{tree}') echo cf323dfb88c853c37ab8455d35453526a6cca561 ;;
    '-C fixture status --porcelain') echo -n "${DIRTY-}" ;;
    *' archive '*) "$REAL_GIT" "$@" ;;
    *) exit 98 ;;
esac
SH
mock probe <<'SH'
[[ $1 == -IB && $2 == "$6/tools/oracles/ramp.py" && $3 == freeze && -x $6/build/benchmarks/paired ]]
SH
mock tar <<'SH'
/usr/bin/tar "$@"
if [[ ${ALTER-} ]]; then echo changed >>"${!#}/tests/fixtures/oracle/ramp.rows"; fi
SH
runner=tools/oracles/ramp.sh
mkdir -p "$work/snapshot/tools/oracles" "$work/snapshot/build/benchmarks"
cp "$runner" "$work/snapshot/$runner"
cp /bin/true "$work/snapshot/build/benchmarks/paired"
"$REAL_GIT" -C "$work/snapshot" init -q
"$REAL_GIT" rev-parse --path-format=absolute --git-path objects >"$work/snapshot/.git/objects/info/alternates"
freeze=(bash "$work/snapshot/$runner" freeze protocol fixture)
expect 0 '' "${freeze[@]}" "$work/export" native
expect 1 '' "${freeze[@]}" "$work/export" native
expect 1 '' env ALTER=1 "${freeze[@]}" "$work/changed" native
expect 1 '' env DIRTY=1 "${freeze[@]}" "$work/dirty" native
[[ ! -e $work/dirty ]]
