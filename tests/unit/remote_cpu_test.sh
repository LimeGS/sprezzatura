#!/usr/bin/env bash
# Run the remote payload over a disposable local transport.
set -eu
cd "$(dirname "$0")/../.."
source tests/unit/ci_test_helpers.sh
runner=(bash tools/ci/remote_cpu.sh)
export TMPDIR=$work/temp
mkdir -p "$TMPDIR/fixture"

mock python3 <<'SH'
[[ $# == 1 && $1 == --version ]]
echo 'Python 3.12'
SH
mock ssh <<'SH'
touch "$TMPDIR/../called"
[[ $# == 12 && $1 == -T && $2 == -a && $3 == -x &&
   $4 == -o && $5 == ClearAllForwardings=yes &&
   $6 == -o && $7 == BatchMode=yes &&
   $8 == -o && $9 == StrictHostKeyChecking=yes &&
   ${10} == -- && ${11} == user@lab ]] || { echo 'Unexpected SSH options or host' >&2; exit 1; }
if [[ ${12} == 'bash -s' ]]; then
    sed 's@/sys/fs/cgroup@${TMPDIR}/fixture@g' | bash -s
    exit
fi
exec /bin/sh -c "${12}"
SH

expect 2 'No readable memory controller' "${runner[@]}" user@lab
echo 'cpu memory pids' > "$TMPDIR/fixture/cgroup.controllers"
expect 0 '' "${runner[@]}" user@lab
grep -Fq 'child cgroup' "$work/stdout"
rm -r "$TMPDIR/fixture"

archive="$work/fixture with spaces.zip"
for rc in 0 7; do
    printf 'echo reached\nexit %s\n' "$rc" > "$work/CHECK.sh"
    (cd "$work" && cmake -E tar cf "$archive" --format=zip CHECK.sh)
    expect "$rc" '' "${runner[@]}" user@lab --pilot "$archive"
    grep -Fq reached "$work/stdout"
    leftovers=$(find "$TMPDIR" -mindepth 1 -print -quit)
    [[ -z $leftovers ]]
done

# The archive exists, so a missing file cannot mask invalid arguments.
rm "$work/called"
expect 64 'Usage:' "${runner[@]}" -oProxyCommand=x
expect 64 'Usage:' "${runner[@]}" user@lab --extra
expect 64 'Usage:' "${runner[@]}" user@lab --golden "$archive" '/opt/py; echo bad' /srv/cli
expect 64 'Usage:' "${runner[@]}" user@lab --golden "$archive" /opt/py ../other
[[ ! -e $work/called ]]
