#!/usr/bin/env bash
# Check the event log that the standalone command writes beside its output.
set -euo pipefail
umask 077
exe=$(realpath "$1")
root=$(mktemp -d "$2/events-XXXXXXXX")
trap 'rm -rf -- "$root"' EXIT
fail() { echo "$1" >&2; exit 1; }
count() { grep -c -- "$2" "$1" || true; }

"$exe" demo --output "$root/scan" > "$root/out"
log=$root/scan.events.jsonl
[[ -f $log ]] || fail "missing demo log"
[[ $(stat -c %a "$log" 2>/dev/null || stat -f %Lp "$log") == 600 ]] || fail "log is not private"
[[ $(head -n 1 "$log") == *'"event":"run.start"'*'"schema":"sprezzatura-events-v1"'*'"command":"demo"'* ]] ||
    fail "invalid first record"
[[ $(tail -n 1 "$log") == *'"event":"run.end"'*'"status":"ok"'*'"result":"COMPLETE"'*'"exit_code":0'* ]] ||
    fail "invalid last record"
for stage in prepare field mesh flatten render; do
    [[ $(count "$log" "\"event\":\"stage.start\",\"stage\":\"$stage\"") == 1 ]] || fail "missing start of $stage"
    [[ $(count "$log" "\"event\":\"stage.end\",\"stage\":\"$stage\",\"status\":\"ok\"") == 1 ]] ||
        fail "missing end of $stage"
done
[[ $(count "$log" '"event":"progress","stage":"field"') -ge 1 ]] || fail "missing field progress"
[[ $(count "$log" '"event":"error"') == 0 ]] || fail "unexpected error record"
# The log stays outside the verified workflow.
"$exe" verify --output "$root/scan/run" > /dev/null
[[ ! -e $root/scan/run.events.jsonl ]] || fail "verify wrote a log"
"$exe" status --output "$root/scan/run" > /dev/null
[[ ! -e $root/scan/run.events.jsonl ]] || fail "status wrote a log"

# A failed command records the complete message and a failed end.
before=$(wc -l < "$log")
if "$exe" demo --output "$root/scan" > /dev/null 2> "$root/err"; then fail "repeated demo succeeded"; fi
[[ $(wc -l < "$log") == $((before + 3)) ]] || fail "failed attempt did not append three records"
tail -n 3 "$log" > "$root/tail"
[[ $(sed -n 1p "$root/tail") == *'"attempt":2,"event":"run.start"'* ]] || fail "attempt was not counted"
[[ $(sed -n 2p "$root/tail") == *'"event":"error","message":"demo directory already exists"'* ]] ||
    fail "missing error record"
[[ $(sed -n 3p "$root/tail") == *'"event":"run.end","status":"error"'*'"exit_code":1'* ]] || fail "missing failed end"
first=$(head -n 1 "$log" | sed 's/.*"run_id":"\([0-9a-f]*\)".*/\1/')
[[ ${#first} == 32 && $(count "$log" "\"run_id\":\"$first\"") == $(wc -l < "$log") ]] || fail "run_id changed"

# A paused run and its resumption share one history.
"$exe" run --config "$root/scan/recipe.json" --output "$root/staged" --until field > "$root/out"
log=$root/staged.events.jsonl
[[ $(tail -n 1 "$log") == *'"status":"ok","result":"PAUSED"'* ]] || fail "pause was not recorded"
"$exe" resume --output "$root/staged" > /dev/null
[[ $(tail -n 1 "$log") == *'"attempt":2,"event":"run.end","status":"ok","result":"COMPLETE"'* ]] ||
    fail "resume was not recorded"
[[ $(count "$log" '"event":"stage.start"') == 5 ]] || fail "resume repeated a stage"

# Selection and refusal through the environment.
SPREZZATURA_EVENTS=off "$exe" demo --output "$root/silent" > /dev/null
[[ ! -e $root/silent.events.jsonl ]] || fail "disabled log was written"
SPREZZATURA_EVENTS="$root/chosen.jsonl" "$exe" demo --output "$root/chosen" > /dev/null
[[ -f $root/chosen.jsonl && ! -e $root/chosen.events.jsonl ]] || fail "selected log path ignored"
if SPREZZATURA_WATCHDOG=maybe "$exe" demo --output "$root/invalid" > /dev/null 2>&1; then
    fail "invalid watchdog policy accepted"
fi
[[ ! -e $root/invalid ]] || fail "invalid policy started work"
echo "native events: PASS"
