set -eu
cd "$(dirname "$0")"
export R="$(cd .. && pwd)"
mkdir -p "$R/log"
printf '%s\n' '168 9 5' '169 8 5' '169 9 5' '168 9 6' '169 9 6' '168 8 5' '168 8 6' '100 5 4' '169 8 6' | xargs -n3 -P5 sh -c '
name=$1-$2-$3
/usr/bin/time -l python retry.py "$R/../real100" "$R/run" "$@" >"$R/log/$name.log" 2>&1
status=$?
echo "$status" >"$R/log/$name.exit.tmp"
mv "$R/log/$name.exit.tmp" "$R/log/$name.exit"
exit "$status"' batch
