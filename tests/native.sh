#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
build=${1:?usage: bash tests/native.sh BUILD_DIRECTORY [BINARY]}
mkdir -p "$build"
if [ "$#" -eq 2 ]; then
    exe=$2
else
    exe=$build/sprezzatura-native
    "${CXX:-g++}" -std=c++20 -O2 -Wall -Wextra -Werror -pedantic -fno-fast-math \
        -ffp-contract=off -I"$root/engine/include" "$root/engine/src/solvers/prepared.cpp" \
        "$root/engine/src/storage/session.cpp" "$root/apps/native/main.cpp" -lcrypto -o "$exe"
fi
tmp=$(mktemp -d "$build"/wf.XXXXXXXX)
trap 'rm -rf "$tmp"' EXIT
reject() {
    local code=0
    "$exe" "$@" >"$tmp/out" 2>"$tmp/error" || code=$?
    if [[ $code != 1 ]] || [[ ! -s "$tmp/error" ]]; then
        echo "Expected rejection, got $code on $*" >&2
        exit 1
    fi
}
ramp=$root/tests/native/ramp.rows
"$exe" canonical "$ramp" > "$tmp/canonical"
cmp "$ramp" "$tmp/canonical"
"$exe" solve "$ramp" "$tmp/run" 1 > "$tmp/paused"
grep -q '"converged":false' "$tmp/paused"
rc=0
"$exe" verify "$ramp" "$tmp/run" > "$tmp/paused.verify" || rc=$?
test "$rc" = 2
cmp "$tmp/paused" "$tmp/paused.verify"
reject solve "$ramp" "$tmp/run" 8
reject resume "$ramp" "$tmp/run" -1

# A different objective, or a competing writer, cannot change CURRENT.
cp "$tmp/run/CURRENT" "$tmp/pointer"
sed 's/^0 2$/0 3/' "$ramp" > "$tmp/other"
reject resume "$tmp/other" "$tmp/run" 12
grep -q incompatible "$tmp/error"
if [[ $(uname) = Linux ]]; then
    ( exec 9<"$tmp/run"; flock -x 9; reject resume "$ramp" "$tmp/run" 1 )
    grep -q 'session lock' "$tmp/error"
fi
cmp "$tmp/pointer" "$tmp/run/CURRENT"
printf 'incomplete' > "$tmp/run/.stage"
"$exe" resume "$ramp" "$tmp/run" 7 > "$tmp/resumed"
"$exe" verify "$ramp" "$tmp/run" > "$tmp/verified"
"$exe" solve "$ramp" "$tmp/continuous" 8 > "$tmp/full"
cmp "$tmp/resumed" "$tmp/full"
cmp "$tmp/verified" "$tmp/full"
cmp "$tmp/run/CURRENT" "$tmp/continuous/CURRENT"
test -f "$tmp/run/$(cat "$tmp/pointer")"
grep -q '"converged":true' "$tmp/full"
# Truncating a generation must block both verify and resume.
gen=$tmp/run/$(cat "$tmp/run/CURRENT")
printf 'damaged' > "$gen"
reject verify "$ramp" "$tmp/run"
reject resume "$ramp" "$tmp/run" 3
grep -q 'checksum mismatch' "$tmp/error"
cmp "$tmp/run/CURRENT" "$tmp/continuous/CURRENT"

for bad in '1 1 1 1 0 0-1' '1 1 1 1 0 0 1e-99999' '1 1 2 2 0 0 1 0 1' '1 1 1 0 1 1 1 1 1 1' '1 1 1 0 1 1 1 2 0 1 0 2' \
           '1 1 2 1 0 0 0' '1 1 1 1 0 0 nan' '1 1 1 1 0 0 1 tail' '1 1 65537 0 0' \
           '1 1 1 0 1 -1 1 1 0 1' '1 1 1 0 1 1 1 1 0' '1 1 2 0 1 1 0 2 0 1 0 1'; do
    echo "WFROWS1 $bad" > "$tmp/malformed"
    reject inspect "$tmp/malformed"
done
# Previously both cases falsely reported convergence at zero with energy zero.
for values in '5e-324 0.25' '1e-300 1e-50'; do
    echo "WFROWS1 1 1 1 0 1 $values 1 0 1" > "$tmp/tiny"
    reject solve "$tmp/tiny" "$tmp/underflow" 5
    grep -Eq 'subnormal|underflow' "$tmp/error"
    test ! -e "$tmp/underflow"
done
echo 'WFROWS1 1 1 2 1 1 0 2 1 1 2 0 -1 1 1' > "$tmp/simple"
"$exe" solve "$tmp/simple" "$tmp/exact" 1 > "$tmp/report"
grep -Fq '"field":[2,3]' "$tmp/report"
grep -Fq '"energy":0,' "$tmp/report"
echo 'WFROWS1 1 1 1 0 2 1 1 1 0 1 3 5 1 0 1' > "$tmp/weighted"
"$exe" solve "$tmp/weighted" "$tmp/average" 1 > "$tmp/result"
grep -Fq '"field":[4]' "$tmp/result"
grep -Fq '"energy":12,' "$tmp/result"
echo 'WFROWS1 1 1 1 1 0 0 -2' > "$tmp/fixed"
"$exe" solve "$tmp/fixed" "$tmp/allfixed" 0 > "$tmp/fixed.json"
grep -q '"converged":true' "$tmp/fixed.json"
grep -Fq '"field":[-2]' "$tmp/fixed.json"
echo 'WFROWS1 1 1 1 1 1 0 0 1 1e-200 1 0 1' > "$tmp/tiny-fixed"
reject --block-size 1 solve "$tmp/tiny-fixed" "$tmp/underflow-fixed" 1
grep -q underflow "$tmp/error"
test ! -e "$tmp/underflow-fixed/CURRENT"
# A nonzero constant row can hide a tiny improvement when summing in FP64.
echo 'WFROWS1 1 1 2 1 3 1 0 1 1 1 0 1 1 1.25 1 1 1 1 -0.9999999999999998 1 0 1' > "$tmp/near"
"$exe" --block-size 1 solve "$tmp/near" "$tmp/schwarz" 1 > "$tmp/blocked"
grep -Fq '"energy":3.5624999999999996,' "$tmp/blocked"
grep -Fq '"method":"multiplicative-schwarz"' "$tmp/blocked"
reject resume "$tmp/near" "$tmp/schwarz" 1
reject --block-size 2 resume "$tmp/near" "$tmp/schwarz" 1
reject --block-size 0 plan "$ramp"
reject --block-size 5 plan "$ramp"
reject --block-size 1 verify "$ramp" "$tmp/continuous"
echo '{"case":"prepared-cpu","status":"PASS"}'
