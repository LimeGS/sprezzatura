#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
build=${1:?usage: bash tests/scripts/native.sh BUILD_DIRECTORY [BINARY]}
mkdir -p "$build"
if [ "$#" -eq 2 ]; then
    exe=$2
else
    exe=$build/sprezzatura-native
    link=(-lcrypto -lz)
    if [[ $(uname) == Linux ]]; then link+=(-ldl); fi
    "${CXX:-g++}" -std=c++20 -pthread -O2 -Wall -Wextra -Werror -pedantic -fno-fast-math \
        -ffp-contract=off -DWF_SDK_CONSOLE=1 -DWF_SDK_ZLIB=1 -I"$root/engine/include" \
        "$root/engine/src/solvers/prepared.cpp" "$root/engine/src/solvers/amg.cpp" \
        "$root/engine/src/storage/session.cpp" "$root/engine/src/workflow/json.cpp" \
        "$root/engine/src/storage/checkpoint.cpp" "$root/engine/src/solvers/"{plan,error}.cpp \
        "$root/apps/native/"{sdk_archive,sdk_arrays}.cpp \
        "$root/apps/native/main.cpp" "$root/apps/native/sdk_console.cpp" \
        "$root/apps/native/sdk_session.cpp" "${link[@]}" -o "$exe"
fi
"$exe" sdk --version | grep -Fxq sprezzatura-sdk-console-v1
tmp=$(mktemp -d "$build"/wf.XXXXXXXX)
trap 'rm -rf "$tmp"' EXIT
# CTest only shows captured output on failure. Report silent grep, test and
# awk failures with the exact assertion and a bounded fixture preview.
diagnose() {
    local status=$1 line=$2 command=$3 file=$4
    printf 'native.sh:%s (exit %s): %s\n' "$line" "$status" "$command" >&2
    if [[ $file == "$tmp/"* && -f $file ]]; then
        head -c 512 "$file" >&2 || :
        printf '\n' >&2
    fi
    exit "$status"
}
trap 'diagnose "$?" "$LINENO" "$BASH_COMMAND" "$_"' ERR
reject() {
    local code=0
    "$exe" "$@" >"$tmp/out" 2>"$tmp/error" || code=$?
    if [[ $code != 1 ]] || [[ ! -s "$tmp/error" ]]; then
        echo "Expected rejection, got $code on $*" >&2
        exit 1
    fi
}
digest_file() {
    if command -v sha256sum >/dev/null; then
        sha256sum < "$1" | cut -c1-64
    else
        shasum -a 256 < "$1" | cut -c1-64
    fi
}
src="$tmp/stopped"
mkdir "$src"
touch "$src/.writer.lock" "$src/uncommitted"
identity='{"grid":{"shape_zyx":[1,1,1],"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]},"frame":"sample","voxel_um":1,"sheet_step":2}'
printf '{"identity":%s}' "$identity" > "$src/RUN.json"
printf 'operator' > "$src/COARSE_OPERATOR.npz"
printf 'correction' > "$src/COARSE_CORRECTION.npy"
cat > "$src/CHECKPOINT.json" <<EOF
{"identity":{"schema":"winding-block-solve-v1","source_identity":$identity,"shape":[1,1,1],"chunk":1},
"shape":[1,1,1],"chunk":1,"chunks":{},"progress":{
"coarse_operator":{"sha256":"$(digest_file "$src/COARSE_OPERATOR.npz")"},
"coarse":{"correction_sha256":"$(digest_file "$src/COARSE_CORRECTION.npy")"}}}
EOF
pin=$(digest_file "$src/CHECKPOINT.json")
run_pin=$(digest_file "$src/RUN.json")
pins=(--checkpoint-sha256 "$pin" --run-sha256 "$run_pin")
reject sdk archive "$src" "$tmp/archive" --checkpoint-sha256 "$run_pin" --run-sha256 "$run_pin"
test ! -e "$tmp/archive"
"$exe" sdk archive "$src" "$tmp/archive" "${pins[@]}" > "$tmp/report"
grep -Fq '"mode":"archive-only"' "$tmp/report"
reject sdk rollback "$tmp/archive" "$tmp/restored" --checkpoint-sha256 "$pin" --trust-legacy-report
reject sdk rollback "$tmp/archive" "$tmp/restored" --checkpoint-sha256 "$run_pin" --run-sha256 "$run_pin"
test ! -e "$tmp/restored"
"$exe" sdk rollback "$tmp/archive" "$tmp/restored" "${pins[@]}" > "$tmp/report"
for member in CHECKPOINT.json RUN.json .writer.lock COARSE_OPERATOR.npz COARSE_CORRECTION.npy; do
    cmp "$src/$member" "$tmp/restored/$member"
done
test ! -e "$tmp/restored/uncommitted"
reject sdk rollback "$tmp/archive" "$tmp/restored" "${pins[@]}"
printf '{"schema":"sprezzatura-block-migration-v1","source":{"checkpoint_sha256":"%s","run_sha256":"%s"}}' \
    "$pin" "$run_pin" > "$tmp/archive/MIGRATION.json"
"$exe" sdk rollback "$tmp/archive" "$tmp/legacy" --checkpoint-sha256 "$pin" --trust-legacy-report > "$tmp/report"
cmp "$src/CHECKPOINT.json" "$tmp/legacy/CHECKPOINT.json"
printf 'changed' > "$tmp/archive/rollback/COARSE_CORRECTION.npy"
reject sdk rollback "$tmp/archive" "$tmp/damaged" "${pins[@]}"
test ! -e "$tmp/damaged"
reject sdk migrate unused "$src" "$tmp/converted"
test ! -e "$tmp/converted"
ramp=$root/engine/tests/ramp.rows
reject --coarse-factor 2 inspect "$ramp"
reject --block-size 1 --coarse-factor 1 inspect "$ramp"
reject --block-size 1 --coarse-factor 65537 inspect "$ramp"
reject --block-size 1 --coarse-factor 2 --coarse-factor 2 inspect "$ramp"
# Both coarse endpoints fixed and the second-difference row cancels under P.
cat >"$tmp/cancel" <<'ROWS'
WFROWS1 1 1 5 2 4
0 2
4 -1
1 0 3 1 1 2 -2 3 1
1 1 1 1 1
1 2 1 2 1
1 3 1 3 1
ROWS
"$exe" --block-size 1 --coarse-factor 4 --spill-rows solve "$tmp/cancel" "$tmp/coarse" 50 >"$tmp/result"
grep -q '"converged":true' "$tmp/result"
reject --block-size 1 resume "$tmp/coarse" 1
# A rounded correction from a nonzero coarse field previously left node 18
# one ulp above its exact value on this diagonal problem.
{
    echo "WFROWS1 1 1 20 0 20"
    for ((i=0;i<20;i++)); do echo "1 $((i%17)) 1 $i 1"; done
} >"$tmp/diagonal"
"$exe" --block-size 2 --coarse-factor 2 solve "$tmp/diagonal" "$tmp/refine" 1 >"$tmp/result"
grep -Fq '"field":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,0,1,2]' "$tmp/result"

"$exe" canonical "$ramp" > "$tmp/canonical"
cmp "$ramp" "$tmp/canonical"
# A warm start is an arbitrary field with fixed nodes and a problem binding.
# The importer must recompute the recurrence at cursor zero in both modes.
problem=$("$exe" inspect "$ramp" | sed -n 's/.*"problem_sha256":"\([0-9a-f]*\)".*/\1/p')
test "${#problem}" = 64
printf 'WFSEED1 %s\n' "$problem" > "$tmp/header"
{
    cat "$tmp/header"
    # little-endian doubles [2, 3, 4, 4]
    printf '\000\000\000\000\000\000\000\100\000\000\000\000\000\000\010\100'
    printf '\000\000\000\000\000\000\020\100\000\000\000\000\000\000\020\100'
} > "$tmp/warm"
"$exe" seed "$ramp" "$tmp/resident-warm" "$tmp/warm" > "$tmp/receipt"
grep -Fq '"field":[2,3,4,4]' "$tmp/receipt"
grep -q '"iterations":0' "$tmp/receipt"
"$exe" --spill-rows seed "$ramp" "$tmp/paged-warm" "$tmp/warm" | cmp "$tmp/receipt" -
"$exe" resume-to "$ramp" "$tmp/resident-warm" 8 > "$tmp/receipt"
grep -q '"converged":true' "$tmp/receipt"
"$exe" --spill-rows resume-to "$ramp" "$tmp/paged-warm" 8 | cmp "$tmp/receipt" -
reject seed "$ramp" "$tmp/resident-warm" "$tmp/warm"
reject --events seed "$ramp" "$tmp/bad-warm" "$tmp/warm"
reject seed "$ramp" "$tmp/bad-warm" "$tmp/header"
reject seed "$tmp/cancel" "$tmp/bad-warm" "$tmp/warm"
ln -s warm "$tmp/indirect"
reject seed "$ramp" "$tmp/bad-warm" "$tmp/indirect"
{ cat "$tmp/warm"; printf x; } > "$tmp/corrupt"
reject --spill-rows seed "$ramp" "$tmp/bad-warm" "$tmp/corrupt"
{ cat "$tmp/header"; printf '\000%.0s' {1..32}; } > "$tmp/corrupt"
reject seed "$ramp" "$tmp/bad-warm" "$tmp/corrupt"
{ head -c 97 "$tmp/warm"; printf '\000\000\000\000\000\000\370\177'; } > "$tmp/corrupt"
reject --spill-rows seed "$ramp" "$tmp/bad-warm" "$tmp/corrupt"
test ! -e "$tmp/bad-warm"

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
# A plain PCG solve must retain a verified zero cursor. Replaying the same
# target from this generation must reconstruct the uninterrupted result.
"$exe" solve "$ramp" "$tmp/seed" 0 > /dev/null
seed=$(cat "$tmp/seed/CURRENT")
cmp "$tmp/continuous/$seed" "$tmp/seed/$seed"
"$exe" resume-to "$ramp" "$tmp/seed" 8 > "$tmp/replayed"
cmp "$tmp/replayed" "$tmp/full"
cmp "$tmp/seed/CURRENT" "$tmp/continuous/CURRENT"
mkdir "$tmp/occupied"
reject solve "$ramp" "$tmp/occupied" 1
test -d "$tmp/occupied"
test ! -e "$tmp/occupied/CURRENT"
ln -s "$tmp/absent" "$tmp/dangling"
reject solve "$ramp" "$tmp/dangling" 1
test -L "$tmp/dangling"
test ! -e "$tmp/absent"
# Truncating a generation must block both verify and resume.
gen=$tmp/run/$(cat "$tmp/run/CURRENT")
printf 'damaged' > "$gen"
reject verify "$ramp" "$tmp/run"
reject resume "$ramp" "$tmp/run" 3
grep -q 'checksum mismatch' "$tmp/error"
cmp "$tmp/run/CURRENT" "$tmp/continuous/CURRENT"

# Frozen output of 2c2ffb93de5cb84082484c918c9b223471b0877d. Each case ran
# solve engine/tests/ramp.rows SESSION 1 with the options below (resident).
# Retain the original trailing spaces and generation names across upgrades.
old=$tmp/history
mkdir "$old"
pcg=f46644a74867331e25ef4c75dfbd78ae9be8a80088e99454ab188b64d76ee6fe
schwarz=f6a1a160ea1f22951cd7c451f8bc9b958531d29655bf9c6992a3605951e823a4
twolevel=a3d6a84ac49a22e2a65ec8168010bca33215fdae1c730ca50e7ef1800e226ddc
amg=6a6f4a97c78b3bdaaf442573949bdcd39e8a2077e6c16d64b2cf9f9ee7c36084
printf '%s\n' "WFPCG1 $problem 1" '2 1 0 1 ' '0 0 2 0 ' \
    '0 0.66666666666666663 1 0.66666666666666663 ' > "$old/$pcg"
printf '%s\n' "WFSCHWARZ1 1 $problem 1" '2 1 0.5 1.5 ' '0 0.5 1.5 0 ' '0 0.25 0.75 0 ' > "$old/$schwarz"
printf '%s\n' "WFSCHWARZ2 1 2 $problem 1" '2 3 4 5 ' '0 0 0 0 ' '0 0 0 0 ' > "$old/$twolevel"
printf '%s\n' "WFAMG1 $problem 1" '2 2.9999999999999996 4.0000000000000009 5.0000000000000009 ' \
    '0 1.9984014443252818e-15 -1.7763568394002503e-15 1.1102230246251565e-16 ' \
    '0 3 4.0000000000000018 5.0000000000000018 ' > "$old/$amg"
# A pin can recover a generation if CURRENT is missing, broken or points elsewhere.
reject resume "$ramp" "$old" 1
"$exe" restart "$ramp" "$old" "$pcg" "$tmp/restart" > "$tmp/receipt"
test ! -e "$old/CURRENT"
grep -Fq "\"source_generation_sha256\":\"$pcg\",\"source_iterations\":1" "$tmp/receipt"
grep -Fq '"iterations":0,"residual_norm":2,' "$tmp/receipt"
grep -Fq '"energy":8,"converged":false' "$tmp/receipt"
grep -Fq '"field":[2,1,0,1]' "$tmp/receipt"
new=$(cat "$tmp/restart/CURRENT")
grep -Fq "\"generation_sha256\":\"$new\"" "$tmp/receipt"
# Jacobi direction is now D^-1 r. It differs from the historical PCG direction.
test "$(sed -n '4p' "$tmp/restart/$new")" = '0 0 1 0 '
printf 'broken' > "$old/CURRENT"
reject resume "$ramp" "$old" 1
"$exe" --spill-rows restart "$ramp" "$old" "$pcg" "$tmp/paged-restart" | cmp "$tmp/receipt" -
test "$(cat "$old/CURRENT")" = broken
"$exe" resume-to "$ramp" "$tmp/restart" 8 > "$tmp/recovered"
"$exe" --spill-rows resume-to "$ramp" "$tmp/paged-restart" 8 | cmp "$tmp/recovered" -
grep -Fq '"field":[2,3,4,5]' "$tmp/recovered"
printf '%s' "$pcg" > "$old/CURRENT"
"$exe" --spill-rows --block-size 1 restart "$ramp" "$old" "$schwarz" "$tmp/one-level" > "$tmp/result"
grep -Fq '"field":[2,1,0.5,1.5]' "$tmp/result"
"$exe" --block-size 1 resume-to "$ramp" "$tmp/one-level" 256 > "$tmp/result"
grep -Fq '"converged":true' "$tmp/result"
"$exe" --block-size 1 --coarse-factor 2 restart "$ramp" "$old" "$twolevel" "$tmp/two-level" > "$tmp/result"
grep -Fq '"iterations":0,"residual_norm":0,' "$tmp/result"
"$exe" --amg restart "$ramp" "$old" "$amg" "$tmp/restart-amg" > "$tmp/result"
grep -Fq '"converged":true' "$tmp/result"
reject --block-size 2 restart "$ramp" "$old" "$schwarz" "$tmp/reject"
reject --block-size 1 restart "$ramp" "$old" "$twolevel" "$tmp/reject"
reject restart "$ramp" "$old" "$amg" "$tmp/reject"
reject restart "$tmp/other" "$old" "$pcg" "$tmp/reject"
reject restart "$ramp" "$old" ../CURRENT "$tmp/reject"
reject restart "$ramp" "$old" "$pcg" "$old"
reject restart "$ramp" "$old" "$pcg" "$tmp/restart"
ln -s "$old" "$tmp/alias"
reject restart "$ramp" "$old" "$pcg" "$tmp/alias/new"
test ! -e "$old/new"
reject --events restart "$ramp" "$old" "$pcg" "$tmp/reject"
if [[ $(uname) = Linux ]]; then
    ( exec 9<"$old"; flock -x 9; reject restart "$ramp" "$old" "$pcg" "$tmp/reject" )
    grep -q 'session lock' "$tmp/error"
fi
test "$(cat "$old/CURRENT")" = "$pcg"
mv "$old/$pcg" "$tmp/intact"
ln -s "$tmp/intact" "$old/$pcg"
reject restart "$ramp" "$old" "$pcg" "$tmp/reject"
rm "$old/$pcg"
printf 'damaged' > "$old/$pcg"
reject restart "$ramp" "$old" "$pcg" "$tmp/reject"
grep -q 'checksum mismatch' "$tmp/error"
test ! -e "$tmp/reject"

# Even a generation carrying its own correct digest must have bounded
# tokens, a valid cursor and exactly three complete canonical vectors.
mkdir "$tmp/invalid-session"
for edit in '1s/ 0$/ 1000001/' '1s/ 0$/ 00000000000000000000000000000000000000000000000000000000000000000/' \
            '2s/^2 /2.00000000000000000000000000 /' '3s/ $//' '4s/$/x/'; do
    sed "$edit" "$tmp/seed/$seed" > "$tmp/bad-generation"
    if command -v sha256sum >/dev/null; then
        digest=$(sha256sum < "$tmp/bad-generation")
    else
        digest=$(shasum -a 256 < "$tmp/bad-generation")
    fi
    digest=${digest%% *}
    mv "$tmp/bad-generation" "$tmp/invalid-session/$digest"
    printf '%s' "$digest" > "$tmp/invalid-session/CURRENT"
    reject --spill-rows resume "$ramp" "$tmp/invalid-session" 1
    grep -Eq 'invalid checkpoint|trailing checkpoint' "$tmp/error"
    reject restart "$ramp" "$tmp/invalid-session" "$digest" "$tmp/reject"
    test ! -e "$tmp/reject"
    test "$digest" = "$(cat "$tmp/invalid-session/CURRENT")"
done

# Decimal exponents must survive canonicalization and checkpoint replay.
echo 'WFROWS1 1 1 1 1 0 0 -.125E+1' > "$tmp/decimal"
"$exe" solve "$tmp/decimal" "$tmp/decimal-run" 1 > "$tmp/decimal-result"
grep -Fq '"field":[-1.25]' "$tmp/decimal-result"
"$exe" verify "$tmp/decimal" "$tmp/decimal-run" | cmp "$tmp/decimal-result" -
for value in '+1' '0x1p2' '1,25' '1e+' '1e9999' '1.0x'; do
    echo "WFROWS1 1 1 1 1 0 0 $value" > "$tmp/malformed"
    reject inspect "$tmp/malformed"
done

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
# Each small row contributes 2^-64. All 4096 together add exactly one
# binary64 ulp to the first row, even when long double has 64 mantissa bits.
awk 'BEGIN {
    print "WFROWS1 1 1 1 1 4097"
    print "0 0"
    print "1 1 1 0 1"
    for (i=0; i<4096; i++) print "1 2.3283064365386963e-10 1 0 1"
}' > "$tmp/small-rows"
"$exe" --block-size 1 solve "$tmp/small-rows" "$tmp/energy" 0 > "$tmp/energy-report"
grep -Fq '"energy":1.0000000000000002,' "$tmp/energy-report"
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
# Energy.lean: independent writes to the same difference row must serialize.
echo 'WFROWS1 1 1 2 0 1 1 2 2 0 1 1 -1' > "$tmp/shared"
"$exe" --workers 2 --block-size 1 schedule "$tmp/shared" > "$tmp/plan"
grep -Fq '"batch_ends":[1,2]' "$tmp/plan"
"$exe" --workers 2 --block-size 1 --spill-rows solve "$tmp/shared" "$tmp/guarded" 1 > "$tmp/result"
grep -Fq '"field":[2,0]' "$tmp/result"
grep -Fq '"energy":0,' "$tmp/result"
# Unsorted columns, multiple terms in one block, nonadjacent dependencies
# and an anchor-only block. Shared anchors never force serialization.
cat > "$tmp/writers" <<'ROWS'
WFROWS1 1 1 12 2 3
0 1
1 4
1 1 5 10 1 4 -1 2 2 5 3 0 -4
1 2 5 8 1 7 -1 6 2 3 3 1 -1
1 3 4 1 1 9 2 11 3 0 1
ROWS
"$exe" --workers 4 --block-size 2 schedule "$tmp/writers" > "$tmp/writer-plan"
grep -Fq '"batch_ends":[2,4,5,6]' "$tmp/writer-plan"
"$exe" --workers 4 --block-size 2 --spill-rows schedule "$tmp/writers" | cmp "$tmp/writer-plan" -
reject --workers 2 solve "$ramp" "$tmp/x" 1
reject --workers 0 --block-size 1 plan "$ramp"
reject --workers 33 --block-size 1 plan "$ramp"
reject --workers 2 --workers 2 --block-size 1 plan "$ramp"
reject --spill-rows --spill-rows plan "$ramp"
reject schedule "$ramp"
reject --spill-rows canonical "$tmp/missing"
# Exercise the streamed parser across a 16 KiB refill and reject an overlong
# token even when it starts in one buffer and ends in the next.
printf '%16381s' '' > "$tmp/boundary"
cat "$ramp" >> "$tmp/boundary"
"$exe" --spill-rows canonical "$tmp/boundary" > "$tmp/copied"
cmp "$ramp" "$tmp/copied"
printf '%16381s%0129d' '' 1 > "$tmp/oversized"
reject --spill-rows inspect "$tmp/oversized"
grep -q 'oversized token' "$tmp/error"
for counts in '16777217 0 0' '256 0 67108865' '65537 0 1 1 1 65537'; do
    echo "WFROWS1 1 1 $counts" > "$tmp/over-limit"
    reject --spill-rows inspect "$tmp/over-limit"
    grep -q 'invalid count or index' "$tmp/error"
done
# Exact node, row and width ceilings admit the header and options. The
# absent first anchor must stop parsing before constructing the row index.
echo 'WFROWS1 256 256 256 1 67108864' > "$tmp/limit"
reject --spill-rows --block-size 16777216 inspect "$tmp/limit"
grep -q 'unexpected end of problem' "$tmp/error"
reject --spill-rows --block-size 16777217 inspect "$tmp/limit"
grep -q 'invalid budget or block size' "$tmp/error"
# Drive the on-disk batch schedule past all eight cache pages.
# The exact minimizer is x[0] = 3 and x[i] = 3 + i % 17. Every block
# reads the hard anchor, including the one-node tail beyond the old limit.
awk 'BEGIN {
    print "WFROWS1 1 1 65537 1 65536"
    print "0 3"
    for (i=1; i<=65536; i++) print 1, i%17, 2, 0, -1, i, 1
}' > "$tmp/large"
reject inspect "$tmp/large"
"$exe" --spill-rows --block-size 1 schedule "$tmp/large" > "$tmp/all-batches"
awk -F'[][]' '{
    n = split($2, ends, ",")
    if (n != 65537) exit 1
    for (i=1; i<=n; i++) if (ends[i] != i) exit 1
    seen=1
} END {if (!seen) exit 1}' "$tmp/all-batches"
stream=(--spill-rows --block-size 2048)
"$exe" "${stream[@]}" solve "$tmp/large" "$tmp/stream" 0 > /dev/null
"$exe" "${stream[@]}" resume "$tmp/large" "$tmp/stream" 1 > "$tmp/large-result"
grep -Fq '"energy":0,"converged":true' "$tmp/large-result"
awk 'NR==2 {
    if (NF != 65537) exit 1
    for (i=1; i<=NF; i++) if ($i != 3 + (i-1)%17) exit 1
    found=1
} END {if (!found) exit 1}' "$tmp/stream/$(cat "$tmp/stream/CURRENT")"
"$exe" "${stream[@]}" --workers 2 solve "$tmp/large" "$tmp/whole" 1 > "$tmp/continuous-result"
cmp "$tmp/stream/CURRENT" "$tmp/whole/CURRENT"
cmp "$tmp/large-result" "$tmp/continuous-result"
# Paged candidate copies are independent. Coarse corrections and concurrent
# blocks that share a 512-value page must produce the exact same minimizer.
"$exe" --spill-rows --block-size 1023 --workers 2 --coarse-factor 64 solve \
    "$tmp/large" "$tmp/coarse-large" 1 > "$tmp/coarse-result"
grep -Fq '"energy":0,"converged":true' "$tmp/coarse-result"
sed -n '2p' "$tmp/stream/$(cat "$tmp/stream/CURRENT")" > "$tmp/expected-field"
sed -n '2p' "$tmp/coarse-large/$(cat "$tmp/coarse-large/CURRENT")" | cmp "$tmp/expected-field" -
# Standalone PCG must load, advance and verify a field beyond the resident limit.
"$exe" --spill-rows solve "$tmp/large" "$tmp/pcg-large" 0 > /dev/null
"$exe" --spill-rows resume-to "$tmp/large" "$tmp/pcg-large" 1 > "$tmp/pcg-large-result"
"$exe" --spill-rows verify "$tmp/large" "$tmp/pcg-large" | cmp "$tmp/pcg-large-result" -
grep -Fq '"energy":0,"converged":true' "$tmp/pcg-large-result"
sed -n '2p' "$tmp/pcg-large/$(cat "$tmp/pcg-large/CURRENT")" | cmp "$tmp/expected-field" -
# A nonlocal row crosses all eight pages of the fine and coarse caches.
# Switch storage in both directions through the same canonical checkpoint.
awk 'BEGIN {
    print "WFROWS1 1 1 8193 0 8194"
    for (i=0; i<8193; i++) print 1, i%7, 1, i, 1
    print 3, 1, 2, 0, -1, 8192, 1
}' > "$tmp/crossed"
# More than eight pages of block starts and insertion positions.
"$exe" --block-size 1 --workers 17 schedule "$tmp/crossed" > "$tmp/many-blocks"
"$exe" --spill-rows --block-size 1 --workers 17 schedule "$tmp/crossed" | cmp "$tmp/many-blocks" -
two=(--block-size 513 --coarse-factor 2)
"$exe" "${two[@]}" solve "$tmp/crossed" "$tmp/resident" 2 > "$tmp/reference"
"$exe" "${two[@]}" solve "$tmp/crossed" "$tmp/mixed" 1 > /dev/null
"$exe" "${two[@]}" --spill-rows resume "$tmp/crossed" "$tmp/mixed" 1 | cmp "$tmp/reference" -
cmp "$tmp/resident/CURRENT" "$tmp/mixed/CURRENT"
"$exe" "${two[@]}" snapshot "$tmp/crossed" "$tmp/mixed" > "$tmp/mixed-snapshot"
grep -Fq '"iterations":2,' "$tmp/mixed-snapshot"
# PCG recurrence vectors must survive both kinds of storage transitions.
# Compare every durable generation and event, including a nonzero residual.
"$exe" --events solve "$tmp/crossed" "$tmp/pcg-ref" 8 > "$tmp/pcg-report" 2> "$tmp/ref-log"
"$exe" --spill-rows --events solve "$tmp/crossed" "$tmp/pcg" 1 > "$tmp/pcg-stop" 2> "$tmp/pcg-log"
rc=0
"$exe" --spill-rows verify "$tmp/crossed" "$tmp/pcg" > "$tmp/pcg-check" || rc=$?
test "$rc" = 2
cmp "$tmp/pcg-stop" "$tmp/pcg-check"
"$exe" snapshot "$tmp/crossed" "$tmp/pcg" > "$tmp/pcg-view"
"$exe" --spill-rows snapshot "$tmp/crossed" "$tmp/pcg" | cmp "$tmp/pcg-view" -
# Deny recurrence scratch during replay of a valid paused PCG generation.
# A resident fallback here would silently advance the pointer.
cp "$tmp/pcg/CURRENT" "$tmp/pcg-pointer"
scratch_status=0
(
    exec 3>&- 4>&- 5>&- 6>&- 7>&- 8>&- 9>&-
    ulimit -n 10
    exec "$exe" --spill-rows resume "$tmp/crossed" "$tmp/pcg" 1
) > /dev/null 2> "$tmp/pcg-no-scratch" || scratch_status=$?
test "$scratch_status" = 1
grep -q 'field scratch unavailable' "$tmp/pcg-no-scratch"
cmp "$tmp/pcg-pointer" "$tmp/pcg/CURRENT"
"$exe" --events resume "$tmp/crossed" "$tmp/pcg" 1 > /dev/null 2>> "$tmp/pcg-log"
"$exe" --spill-rows --events resume-to "$tmp/crossed" "$tmp/pcg" 8 > "$tmp/pcg-final" 2>> "$tmp/pcg-log"
cmp "$tmp/pcg-log" "$tmp/ref-log"
cmp "$tmp/pcg-final" "$tmp/pcg-report"
"$exe" verify "$tmp/crossed" "$tmp/pcg" | cmp "$tmp/pcg-report" -
diff -r "$tmp/pcg-ref" "$tmp/pcg"
printf damaged > "$tmp/pcg/$(cat "$tmp/pcg/CURRENT")"
reject --spill-rows resume "$tmp/crossed" "$tmp/pcg" 1
grep -q 'checksum mismatch' "$tmp/error"
cmp "$tmp/pcg/CURRENT" "$tmp/pcg-ref/CURRENT"
# A single wide local correction also crosses the eviction boundary.
"$exe" --block-size 8193 solve "$tmp/crossed" "$tmp/one" 1 > "$tmp/one-report"
"$exe" --spill-rows --block-size 8193 solve "$tmp/crossed" "$tmp/one-paged" 1 | cmp "$tmp/one-report" -
cmp "$tmp/one/CURRENT" "$tmp/one-paged/CURRENT"
# AMG is opt-in, with its own checkpoint identity. The exact minimizer
# follows from the telescoping differences and the nonzero hard anchor.
reject --amg --amg inspect "$ramp"
reject --amg --spill-rows inspect "$ramp"
reject --amg --workers 1 inspect "$ramp"
reject --amg --block-size 1 solve "$ramp" "$tmp/unavailable" 0
test ! -e "$tmp/unavailable"
"$exe" --amg canonical "$ramp" | cmp "$ramp" -
"$exe" --amg solve "$tmp/fixed" "$tmp/amg-fixed" 1 > /dev/null
"$exe" --amg verify "$tmp/fixed" "$tmp/amg-fixed" > "$tmp/amg-fixed-result"
grep -Fq '"field":[-2]' "$tmp/amg-fixed-result"
"$exe" --amg solve "$tmp/weighted" "$tmp/amg-scalar" 1 > "$tmp/amg-one"
grep -Fq '"method":"amg-pcg","amg_levels":1,' "$tmp/amg-one"
grep -Fq '"field":[4]' "$tmp/amg-one"
reject --amg resume "$tmp/weighted" "$tmp/average" 1
reject resume "$tmp/weighted" "$tmp/amg-scalar" 1
reject --amg inspect "$tmp/cancel"
grep -q 'scalar rows or differences' "$tmp/error"
reject --amg inspect "$tmp/crossed"
grep -q 'AMG input limit' "$tmp/error"
awk 'BEGIN {
    print "WFROWS1 1 1 1 0 32769"
    for (i=0; i<32769; i++) print 1, 1, 1, 0, 1
}' > "$tmp/amg-many"
reject --amg inspect "$tmp/amg-many"
grep -q 'AMG input limit' "$tmp/error"
echo 'WFROWS1 1 1 3 0 2 1 1 1 0 1 1 0 2 1 -1 2 1' > "$tmp/floating"
reject --amg solve "$tmp/floating" "$tmp/no-ground" 1
grep -q 'ground in every free component' "$tmp/error"
test ! -e "$tmp/no-ground"
echo 'WFROWS1 1 1 2 0 2 1 0 1 0 1 1e-20 0 1 1 1' > "$tmp/poor"
reject --amg inspect "$tmp/poor"
grep -q 'ill-conditioned AMG coarse operator' "$tmp/error"
awk 'BEGIN {
    print "WFROWS1 1 1 65 0 65"
    for (i=0; i<65; i++) print 1, i, 1, i, 1
}' > "$tmp/isolated"
reject --amg inspect "$tmp/isolated"
grep -q 'coarsening stalled' "$tmp/error"
awk 'BEGIN {
    print "WFROWS1 1 1 129 1 128"
    print "0 -1.125"
    for (i=1; i<129; i++) print 1, (i*7%19 - (i-1)*7%19)/8, 2, i-1, -1, i, 1
}' > "$tmp/amg-chain"
"$exe" --events --amg solve "$tmp/amg-chain" "$tmp/amg-split" 2 > "$tmp/amg-stop" 2>"$tmp/amg-log"
grep -Fq '"method":"amg-pcg","amg_levels":2,' "$tmp/amg-stop"
grep -Fq '"event":"IterationCommitted","iterations":2,' "$tmp/amg-log"
cp "$tmp/amg-split/CURRENT" "$tmp/amg-pointer"
reject resume "$tmp/amg-chain" "$tmp/amg-split" 1
cmp "$tmp/amg-pointer" "$tmp/amg-split/CURRENT"
"$exe" --amg snapshot "$tmp/amg-chain" "$tmp/amg-split" > "$tmp/amg-view"
grep -Fq "$(cat "$tmp/amg-pointer")" "$tmp/amg-view"
"$exe" --amg resume-to "$tmp/amg-chain" "$tmp/amg-split" 128 > "$tmp/amg-finish"
"$exe" --amg solve "$tmp/amg-chain" "$tmp/amg-all" 128 | cmp "$tmp/amg-finish" -
"$exe" --amg verify "$tmp/amg-chain" "$tmp/amg-split" | cmp "$tmp/amg-finish" -
cmp "$tmp/amg-split/CURRENT" "$tmp/amg-all/CURRENT"
awk 'NR==1 {if ($1 != "WFAMG1" || $3 <= 2) exit 1}
NR==2 {
    if (NF != 129) exit 1
    for (i=1; i<=NF; i++) {
        d=$i - (((i-1)*7%19)-9)/8
        if (d < -1e-8 || d > 1e-8) exit 1
    }
    found=1
} END {if (!found) exit 1}' "$tmp/amg-all/$(cat "$tmp/amg-all/CURRENT")"
# Strong-edge normalization must handle a uniform weight rescaling even
# when a product of two diagonal entries would overflow or be subnormal.
for weight in 1e-160 1e160; do
    awk -v w="$weight" 'BEGIN {
        print "WFROWS1 1 1 66 1 65"
        print "0 0"
        for (i=0; i<65; i++) print w, 0.25, 2, i, -1, i+1, 1
    }' > "$tmp/scaled"
    "$exe" --amg plan "$tmp/scaled" > "$tmp/plan"
    grep -Fq '"amg_levels":2,' "$tmp/plan"
    "$exe" --amg solve "$tmp/scaled" "$tmp/amg-$weight" 128 > "$tmp/solution"
    grep -Fq '"converged":true' "$tmp/solution"
    awk 'NR==2 {
        if (NF != 66) exit 1
        for (i=1; i<=NF; i++) {
            d=$i - (i-1)/4
            if (d < -1e-8 || d > 1e-8) exit 1
        }
        found=1
    } END {if (!found) exit 1}' "$tmp/amg-$weight/$(cat "$tmp/amg-$weight/CURRENT")"
done
# Refusing scratch must preserve the previous generation and its digest.
scratch_status=0
(
    # Leave exactly seven descriptors for the input, scratch and checkpoint.
    exec 3>&- 4>&- 5>&- 6>&- 7>&- 8>&- 9>&-
    ulimit -n 10
    exec "$exe" "${stream[@]}" resume "$tmp/large" "$tmp/stream" 1
) >/dev/null 2>"$tmp/no-scratch" || scratch_status=$?
test "$scratch_status" = 1
grep -q 'field scratch unavailable' "$tmp/no-scratch"
cmp "$tmp/stream/CURRENT" "$tmp/whole/CURRENT"
"$exe" "${stream[@]}" verify "$tmp/large" "$tmp/stream" | cmp "$tmp/large-result" -
# The canonical expansion of short decimals can exceed 192 MiB. Use
# sparse files to check that the parser is reached at exactly 8704 MiB.
dd if=/dev/zero of="$tmp/oversized-file" bs=1 count=1 seek=$((8704*1024*1024-1)) 2>/dev/null
reject --spill-rows inspect "$tmp/oversized-file"
grep -q 'oversized token' "$tmp/error"
printf x >> "$tmp/oversized-file"
reject --spill-rows inspect "$tmp/oversized-file"
grep -q 'bounded regular file' "$tmp/error"
# A read-only stderr rejects the event after publication. Stop there and
# recover through a snapshot instead of silently losing subsequent events.
event_status=0
"$exe" --events --block-size 4 solve "$root/tests/fixtures/oracle/coupled.rows" "$tmp/no-log" 3 \
    >"$tmp/no-log.out" 2</dev/null || event_status=$?
test "$event_status" = 1
"$exe" --block-size 4 snapshot "$root/tests/fixtures/oracle/coupled.rows" "$tmp/no-log" > "$tmp/notice"
grep -Fq '"iterations":1,' "$tmp/notice"
grep -Fq "$(cat "$tmp/no-log/CURRENT")" "$tmp/notice"
# Ignoring SIGPIPE for event delivery must never hide failed stdout writes.
output_status=0
"$exe" --events solve "$ramp" "$tmp/no-output" 1 1</dev/null 2>"$tmp/lost" || output_status=$?
test "$output_status" = 1
grep -q 'result output failed' "$tmp/lost"
"$exe" snapshot "$ramp" "$tmp/no-output" > "$tmp/durable"
grep -Fq '"iterations":1,' "$tmp/durable"
# Stop PCG after receiving a durable cursor. A FIFO establishes readiness,
# so no time-based scheduling assumptions or sleep are needed.
awk 'BEGIN {
    print "WFROWS1 1 1 8192 1 8191"
    print "0 0"
    for (i=1; i<8192; i++) print 1, 1, 2, i-1, -1, i, 1
}' > "$tmp/chain"
mkfifo "$tmp/events"
"$exe" --events solve "$tmp/chain" "$tmp/interrupted" 8191 > "$tmp/pcg-result" 2> "$tmp/events" &
pid=$!
exec 8< "$tmp/events"
IFS= read -r first <&8
kill -TERM "$pid"
{ printf '%s\n' "$first"; cat <&8; } > "$tmp/pcg-events"
exec 8<&-
stopped=0
wait "$pid" || stopped=$?
test "$stopped" = 143
grep -Fq '"event":"IterationCommitted","iterations":1,' <<< "$first"
tail -1 "$tmp/pcg-events" | grep -Fq "$(cat "$tmp/interrupted/CURRENT")"
steps=$(wc -l < "$tmp/pcg-events")
test "$steps" -gt 0
test "$steps" -lt 8191
grep -Fq '"iterations":'"$((steps))," "$tmp/pcg-result"
"$exe" resume "$tmp/chain" "$tmp/interrupted" 1 > "$tmp/after-signal"
"$exe" solve "$tmp/chain" "$tmp/uninterrupted" "$((steps+1))" > "$tmp/no-signal"
cmp "$tmp/after-signal" "$tmp/no-signal"
cmp "$tmp/interrupted/CURRENT" "$tmp/uninterrupted/CURRENT"
# A hard kill loses all anonymous files. Rebuild them solely from the
# durable cursor and match an uninterrupted resident run at the next step.
mkfifo "$tmp/paged-events"
"$exe" --spill-rows --events solve "$tmp/chain" "$tmp/killed" 8191 > /dev/null 2> "$tmp/paged-events" &
pid=$!
exec 8< "$tmp/paged-events"
IFS= read -r first <&8
kill -KILL "$pid"
exec 8<&-
stopped=0
wait "$pid" 2>/dev/null || stopped=$?
test "$stopped" = 137
grep -Fq '"event":"IterationCommitted","iterations":1,' <<< "$first"
steps=$(awk 'NR == 1 && $1 == "WFPCG1" {print $3}' "$tmp/killed/$(cat "$tmp/killed/CURRENT")")
test "$steps" -gt 0
test "$steps" -lt 8191
"$exe" --spill-rows resume-to "$tmp/chain" "$tmp/killed" "$((steps+1))" > "$tmp/rebuilt"
"$exe" solve "$tmp/chain" "$tmp/killed-ref" "$((steps+1))" | cmp "$tmp/rebuilt" -
cmp "$tmp/killed/CURRENT" "$tmp/killed-ref/CURRENT"
reject --events verify "$ramp" "$tmp/continuous"
# Worker failure must not publish a partial sweep. The first local solve
# detects an underflowing dot product despite a finite global energy.
echo 'WFROWS1 1 1 2 0 3 1 1 1 0 1e-150 1 0 1 0 1e15 1 1 1 1 1' > "$tmp/overflow"
# Ordinary PCG fails during its first product on the same data. The error
# must still reach the caller and leave a durable, verifiable cursor zero.
reject solve "$tmp/overflow" "$tmp/pcg-failed" 1
grep -q underflow "$tmp/error"
"$exe" solve "$tmp/overflow" "$tmp/pcg-zero" 0 > "$tmp/pcg-initial"
cmp "$tmp/pcg-failed/CURRENT" "$tmp/pcg-zero/CURRENT"
"$exe" resume-to "$tmp/overflow" "$tmp/pcg-failed" 0 | cmp "$tmp/pcg-initial" -
reject --workers 2 --block-size 1 solve "$tmp/overflow" "$tmp/failed" 1
grep -q underflow "$tmp/error"
"$exe" --block-size 1 --spill-rows solve "$tmp/overflow" "$tmp/before" 0 > /dev/null
cmp "$tmp/failed/CURRENT" "$tmp/before/CURRENT"
echo '{"case":"prepared-cpu","status":"PASS"}'
