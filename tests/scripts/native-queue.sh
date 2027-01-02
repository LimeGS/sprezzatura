#!/usr/bin/env bash
set -euo pipefail
umask 077
exe=$(realpath "$1")
root=$(mktemp -d "$2/queue-XXXXXXXX")
queue=$root/pending
job=$root/job
pid=
cleanup() {
    if [[ -n $pid ]]; then kill "$pid" 2>/dev/null || true; wait "$pid" || true; fi
    rm -rf -- "$root"
}
trap cleanup EXIT
mkdir "$root/empty"
clean=(env -i PATH="$root/empty" HOME="$root" LC_ALL=C ASAN_OPTIONS="${ASAN_OPTIONS-}" UBSAN_OPTIONS="${UBSAN_OPTIONS-}" "$exe")
serve=("${clean[@]}" worker --root "$root" --queue pending)
hash() { sha256sum "$1" | cut -d' ' -f1; }
once() {
    local code=0
    "${serve[@]}" --once > "$root/out" 2> "$root/err" || code=$?
    if [[ $code != "$1" ]]; then
        cat "$root/out" "$root/err" >&2
        echo "expected exit $1, got $code" >&2
        exit 1
    fi
    if [[ $# -eq 2 ]]; then grep -Fq "$2" "$root/out"; fi
}
submit() {
    local id=$1 output=$2
    cat > "$queue/inbox/.staging" <<EOF
{"schema":"sprezzatura-attempt-v1","attempt_id":"$id","workspace":"job",
 "binary_sha256":"$binary","output_path":"$output","config_sha256":"$config",
 "argv":["sprezzatura","run","--config","recipe.json","--iterations","0","--output","$output"]}
EOF
    mv "$queue/inbox/.staging" "$queue/inbox/$id.json"
}
check_result() {
    local id=$1 status=$2
    local result=$queue/results/$id event=$queue/events/$id/event.json
    test ! -e "$queue/inbox/$id.json"
    test "$(stat -c %a "$queue/claimed/$id.json")" = 600
    test "$(stat -c %a "$result")" = 700
    for file in "$event" "$result/event.json" "$result/result.json"; do
        test "$(stat -c %a "$file")" = 600
        grep -Fq '"attempt_id":"'"$id"'"' "$file"
        grep -Fq '"assignment_sha256":"'"$(hash "$queue/claimed/$id.json")"'"' "$file"
    done
    grep -Fq '"status":"'"$status"'"' "$result/event.json"
    grep -Fq '"result_sha256":"'"$(hash "$result/result.json")"'"' "$result/event.json"
}

"${clean[@]}" demo --output "$job" > /dev/null
binary=$(hash "$exe")
config=$(hash "$job/recipe.json")
once 0 IDLE
for d in "$queue" "$queue"/{claimed,inbox,events,results,rejected}; do test "$(stat -c %a "$d")" = 700; done
if "${clean[@]}" worker --root "$root" --queue ../escape --once 2>/dev/null; then exit 1; fi
if "${clean[@]}" worker --root "$root" --queue . --once 2>/dev/null; then exit 1; fi
chmod 0755 "$queue/inbox"
once 1
chmod 0700 "$queue/inbox"
(
    exec 9<"$queue"
    flock -xn 9
    once 1
    grep -Fq 'busy' "$root/err"
)
echo partial > "$queue/inbox/.unpublished"
once 0 IDLE

# Linked, overly permissive and misnamed files never enter claimed/.
# Each one moves to rejected/ with its reason and the queue keeps going.
rejected() {
    local dir=$queue/rejected/$1
    test "$(stat -c %a "$dir")" = 700
    test "$(stat -c %a "$dir/event.json")" = 600
    grep -Fq '"status":"REJECTED"' "$dir/event.json"
    grep -Fq "$2" "$dir/event.json"
}
test "$(stat -c %a "$queue/rejected")" = 700
submit a product
ln -s a.json "$queue/inbox/0.json"
once 6 REJECTED
test -L "$queue/rejected/0/entry"
rejected 0 'owned 0600'
test -f "$queue/inbox/a.json"
ln "$queue/inbox/a.json" "$root/alias"
once 6 REJECTED
rejected a 'without links'
rm "$root/alias"
submit a product
chmod 0644 "$queue/inbox/a.json"
once 6 REJECTED
rejected a-1 'owned 0600'
echo '{}' > "$queue/inbox/editor.json~"
once 6 REJECTED
rejected editor_json_ 'invalid assignment filename'
test ! -e "$job/product"
submit a product
touch "$queue/STOP"
once 0 STOPPED
test -f "$queue/inbox/a.json"
rm "$queue/STOP"
once 3 PAUSED
check_result a PAUSED
grep -Fq '"status":"CLAIMED"' "$queue/events/a/event.json"
grep -Fq '"status":"PAUSED"' "$queue/results/a/result.json"
cmp "$root/out" "$queue/results/a/event.json"
manifest=$(hash "$job/product/RUN.json")

# A duplicate cannot replace an earlier result or trigger another mutation.
submit a unexpected
once 6 REJECTED
rejected a-2 'duplicate'
test ! -e "$queue/inbox/a.json"
test ! -e "$job/unexpected"
check_result a PAUSED

submit mismatch unexpected
mv "$queue/inbox/mismatch.json" "$queue/inbox/b.json"
once 1 FAILED
check_result b FAILED
grep -Fq 'match filename' "$queue/results/b/result.json"
submit c unexpected
sed -i 's/"workspace":"job"/"workspace":"pending"/' "$queue/inbox/c.json"
once 1 FAILED
check_result c FAILED
grep -Fq 'outside queue' "$queue/results/c/result.json"
submit d unexpected
sed -i "s/$binary/stale/" "$queue/inbox/d.json"
once 1 FAILED
check_result d FAILED
grep -Fq 'executable' "$queue/results/d/result.json"
test ! -e "$job/unexpected"

# Simulate abrupt loss immediately after renaming a claim and after a
# completed mutation but before terminal publication. Neither is retried.
submit interrupted unexpected
mv "$queue/inbox/interrupted.json" "$queue/claimed/"
once 5 RECONCILIATION_REQUIRED
check_result interrupted RECONCILIATION_REQUIRED
test ! -e "$job/unexpected"
mv "$queue/results/a" "$root/precrash"
once 5 RECONCILIATION_REQUIRED
check_result a RECONCILIATION_REQUIRED
once 0 IDLE
test "$(hash "$job/product/RUN.json")" = "$manifest"

# Explicit recovery with a fresh pinned ID. Continuous polling uses no
# networking, child process, Python, or lookup on PATH.
# CLI-056: a misnamed entry cannot stop the continuous consumer.
echo '{}' > "$queue/inbox/0invalid.json~"
"${serve[@]}" > "$root/log" 2> "$root/err" &
pid=$!
cat > "$queue/inbox/.resume" <<EOF
{"schema":"sprezzatura-attempt-v1","attempt_id":"resume","workspace":"job",
 "binary_sha256":"$binary","output_path":"product","manifest_sha256":"$manifest",
 "argv":["sprezzatura","resume","--output","product"]}
EOF
mv "$queue/inbox/.resume" "$queue/inbox/resume.json"
for _ in $(seq 1 600); do
    if [[ -d $queue/results/resume ]]; then break; fi
    if ! kill -0 "$pid" 2>/dev/null; then cat "$root/err" >&2; exit 1; fi
    sleep .1
done
rejected 0invalid_json_ 'invalid assignment filename'
check_result resume SUCCEEDED
grep -Fq '"status":"COMPLETE"' "$queue/results/resume/result.json"
cmp "$job/run/field/data/field.npy" "$job/product/field/data/field.npy"
touch "$queue/STOP"
wait "$pid"
pid=
grep -Fq 'STOPPED' "$root/log"
rm "$queue/STOP"
once 0 IDLE
mv "$queue/claimed/resume.json" "$root/held.json"
once 1
grep -Fq 'orphan event or result' "$root/err"
mv "$root/held.json" "$queue/claimed/resume.json"
saved="$queue/results/resume/event.json"
cp "$saved" "$root/baseline.json"
for edit in 's/SUCCEEDED/FAILED/' 's/"exit_code":0/"exit_code":3/'; do
    sed "$edit" "$root/baseline.json" > "$saved"
    once 1
    grep -Fq 'event and result disagree' "$root/err"
done
cp "$root/baseline.json" "$saved"
once 0 IDLE
echo tampered >> "$queue/results/resume/result.json"
once 1
grep -Fq 'changed result' "$root/err"
