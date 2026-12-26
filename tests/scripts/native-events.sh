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

# The readers report the finished attempt without changing the log.
sum=$(sha256sum "$log")
"$exe" monitor --output "$root/scan" --once > "$root/view"
grep -Fq '"schema":"sprezzatura-monitor-v1"' "$root/view" && grep -Fq '"state":"ok"' "$root/view" ||
    fail "invalid snapshot"
"$exe" monitor --log "$log" > "$root/line"
[[ $(wc -l < "$root/line") == 1 && $(cat "$root/line") == *" ok attempt 1 "* ]] || fail "invalid monitor line"
"$exe" report --output "$root/scan" > "$root/report"
grep -Fq '"schema":"sprezzatura-report-v1"' "$root/report" && grep -Fq '"stage":"render","status":"ok"' "$root/report" ||
    fail "invalid report"
[[ $(sha256sum "$log") == "$sum" ]] || fail "a reader changed the log"
[[ ! -e $root/scan.events.jsonl.events.jsonl ]] || fail "a reader wrote a log"
if "$exe" monitor --output "$root/absent" --once > /dev/null 2>&1; then fail "monitor read a missing log"; fi
if "$exe" monitor --output "$root/scan" --log "$log" > /dev/null 2>&1; then fail "two log selectors accepted"; fi

# A failed command records the complete message and a failed end.
before=$(wc -l < "$log")
if "$exe" demo --output "$root/scan" > /dev/null 2> "$root/err"; then fail "repeated demo succeeded"; fi
[[ $(wc -l < "$log") == $((before + 3)) ]] || fail "failed attempt did not append three records"
tail -n 3 "$log" > "$root/tail"
[[ $(sed -n 1p "$root/tail") == *'"attempt":2,"event":"run.start"'* ]] || fail "attempt was not counted"
[[ $(sed -n 2p "$root/tail") == *'"event":"error","message":"demo directory already exists","class":"input"'* ]] ||
    fail "missing error record"
grep -Fq 'sprezzatura: input error: demo directory already exists' "$root/err" || fail "stderr lacks the error class"
[[ $(sed -n 3p "$root/tail") == *'"event":"run.end","status":"error"'*'"exit_code":1'* ]] || fail "missing failed end"
code=0
"$exe" monitor --output "$root/scan" --once > "$root/view" || code=$?
[[ $code == 6 ]] && grep -Fq '"error":"demo directory already exists"' "$root/view" || fail "failed attempt must exit 6"
grep -Fq '"error_class":"input"' "$root/view" || fail "monitor lacks the error class"
first=$(head -n 1 "$log" | sed 's/.*"run_id":"\([0-9a-f]*\)".*/\1/')
[[ ${#first} == 32 && $(count "$log" "\"run_id\":\"$first\"") == $(wc -l < "$log") ]] || fail "run_id changed"

# A paused run and its resumption share one history.
"$exe" run --config "$root/scan/recipe.json" --output "$root/staged" --until field > "$root/out"
log=$root/staged.events.jsonl
[[ $(tail -n 1 "$log") == *'"status":"ok","result":"PAUSED"'* ]] || fail "pause was not recorded"
code=0
"$exe" monitor --output "$root/staged" --once > /dev/null || code=$?
[[ $code == 3 ]] || fail "paused run must exit 3"
"$exe" resume --output "$root/staged" > /dev/null
[[ $(tail -n 1 "$log") == *'"attempt":2,"event":"run.end","status":"ok","result":"COMPLETE"'* ]] ||
    fail "resume was not recorded"
[[ $(count "$log" '"event":"stage.start"') == 5 ]] || fail "resume repeated a stage"

# A live run is followed until it ends. A killed run reads as lost.
SPREZZATURA_HEARTBEAT_SECONDS=0.05 "$exe" run --config "$root/scan/recipe.json" --output "$root/live" \
    --iterations 1000000 > /dev/null &
pid=$!
for _ in $(seq 100); do [[ -s $root/live.events.jsonl ]] && break; sleep 0.05; done
"$exe" monitor --output "$root/live" --interval 0.05 > "$root/follow"
wait "$pid"
[[ $(tail -n 1 "$root/follow") == *" ok attempt 1 "* ]] || fail "monitor did not follow the run to its end"
sleep 30 &
sleeper=$!
printf '{"v":1,"seq":0,"time":"2026-12-14T00:00:00.000Z","elapsed_s":0,"run_id":"%s","attempt":1,"event":"run.start","schema":"sprezzatura-events-v1","command":"test","host":"%s","pid":%s,"binary_sha256":"","output":"x","watchdog":"warn","heartbeat_seconds":30,"stall_seconds":900}\n' \
    "$(printf 'a%.0s' $(seq 32))" "$(hostname)" "$sleeper" > "$root/fake.jsonl"
"$exe" monitor --log "$root/fake.jsonl" --once | grep -Fq '"state":"running"' || fail "live process not seen"
kill -9 "$sleeper"; wait "$sleeper" 2>/dev/null || true
code=0
"$exe" monitor --log "$root/fake.jsonl" --once > "$root/view" || code=$?
[[ $code == 6 ]] && grep -Fq '"state":"lost"' "$root/view" || fail "dead process must read as lost"

# Selection and refusal through the environment.
SPREZZATURA_EVENTS=off "$exe" demo --output "$root/silent" > /dev/null
[[ ! -e $root/silent.events.jsonl ]] || fail "disabled log was written"
SPREZZATURA_EVENTS="$root/chosen.jsonl" "$exe" demo --output "$root/chosen" > /dev/null
[[ -f $root/chosen.jsonl && ! -e $root/chosen.events.jsonl ]] || fail "selected log path ignored"
if SPREZZATURA_WATCHDOG=maybe "$exe" demo --output "$root/invalid" > /dev/null 2>&1; then
    fail "invalid watchdog policy accepted"
fi
[[ ! -e $root/invalid ]] || fail "invalid policy started work"
if SPREZZATURA_LOG_LEVEL=verbose "$exe" demo --output "$root/invalid-lvl" > /dev/null 2>&1; then
    fail "invalid log level accepted"
fi
[[ ! -e $root/invalid-lvl ]] || fail "invalid log level started work"

# Standard log levels, timestamps, text mirror file and `sprezzatura logs` reader.
SPREZZATURA_LOG_LEVEL=DEBUG SPREZZATURA_LOG_FILE=auto "$exe" demo --output "$root/logged" > /dev/null
[[ -f $root/logged.events.jsonl && -f $root/logged.log ]] || fail "missing auto text log"
[[ $(stat -c %a "$root/logged.log" 2>/dev/null || stat -f %Lp "$root/logged.log") == 600 ]] ||
    fail "text log is not private"
grep -Eq '^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z \[INFO\]' "$root/logged.log" ||
    fail "text log lacks ISO-8601 timestamp and standard level"
grep -Fq '"level":"INFO"' "$root/logged.events.jsonl" || fail "event log lacks level field"
grep -Fq '"event":"log"' "$root/logged.events.jsonl" || fail "event log lacks structured stage log records"
"$exe" logs --output "$root/logged" --level INFO > "$root/logs.txt"
grep -Eq '^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z \[INFO\] \[a1\]' "$root/logs.txt" ||
    fail "logs command output lacks timestamp/level"
"$exe" logs --output "$root/logged" --stage field --json > "$root/logs-field.jsonl"
[[ -s $root/logs-field.jsonl ]] && grep -Fq '"stage":"field"' "$root/logs-field.jsonl" ||
    fail "logs --stage --json filter failed"
[[ ! -e $root/logged.events.jsonl.events.jsonl ]] || fail "logs reader wrote a log"
echo "native events: PASS"
