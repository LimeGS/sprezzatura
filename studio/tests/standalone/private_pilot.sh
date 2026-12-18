#!/usr/bin/env bash
# Exercise the driver in a disposable checkout. All external checks are stand-ins.
set -euo pipefail
driver=$(realpath "$(dirname "$0")/../../../tools/qualification/private_pilot.sh")
cd "$1"
mkdir -p 'repo/tools/qualification' repo/studio/.venv/bin repo/build repo/tools/ci repo/tests/scripts fake backup
cp "$driver" repo/tools/qualification/
export PATH="$PWD/fake:$PATH"
export STUDIO_SMOKE_BEARER_TOKEN=owner-test PILOT_OTHER_TOKEN=other-test STUDIO_SECRET=omit
export PILOT_ORIGIN=https://studio.example PILOT_PROJECT=project PILOT_BACKUP=$PWD/backup
echo '{"images":{"api":"control","scheduler":"control","preview":"preview","worker":"worker"}}' > backup/manifest.json
PILOT_MANIFEST_SHA256=$(sha256sum < backup/manifest.json | cut -c1-64)
export PILOT_MANIFEST_SHA256
cat > fake/check <<'FAKE'
#!/usr/bin/env bash
set -eu
if [[ ${2-} == studio/tools/private_pilot.py ]]; then
    [[ $STUDIO_SMOKE_BEARER_TOKEN == owner-test && $PILOT_OTHER_TOKEN == other-test ]]
    printf '%064d\n' 8
    exit
fi
[[ -z ${STUDIO_SMOKE_BEARER_TOKEN+x}${PILOT_OTHER_TOKEN+x}${STUDIO_SECRET+x} ]]
case ${0##*/}:$1 in
    uname:*) echo 'Linux x86_64' ;;
    git:rev-parse) echo candidate ;;
    git:status) ;;
    cmake:*) touch build/sprezzatura build/libsprezzatura.so ;;
    docker:build) echo "${10}" > "${12}" ;;
    docker:run)
        if [[ $* == *native_catalog* ]]; then
            echo '{"contract_digest":"expected"}'
        else
            printf '%064d\n' 1
            if [[ $* == *worker* ]]; then printf '%064d  /usr/local/bin/sprezzatura\n' "${WORKER_PIN:-1}"; fi
        fi ;;
    python3.12:-I|python3.12:*/sdk_commands_test.py|python:-m) ;;
    *) exit 88 ;;
esac
FAKE
chmod +x fake/check
for tool in git uname docker python3.12 cmake; do ln -s check "fake/$tool"; done
ln -s "$PWD/fake/check" repo/studio/.venv/bin/python
echo '[[ $STUDIO_PILOT_POSTGRES == 1 ]]' > repo/tools/ci/native_studio.sh
echo 'exit "${CROP_EXIT:-0}"' > repo/tests/scripts/native-real-crop.sh
cd repo
printf '%s\n' "CMAKE_HOME_DIRECTORY:INTERNAL=$PWD" CMAKE_BUILD_TYPE:STRING=Release \
    WF_CUDA:BOOL=OFF WF_CT:BOOL=ON WF_WORKFLOW:BOOL=ON > build/CMakeCache.txt
pilot=tools/qualification/private_pilot.sh
if TMPDIR="$PWD/build" bash "$pilot" '' build 2>error; then exit 1; fi
grep -q outside error
[[ $(ls -A build) == CMakeCache.txt ]]
check() {
    local code=0
    bash "$pilot" "../$1" build || code=$?
    [[ $code == "$2" ]]
    jq -e "$3" "../$1/result.json" >/dev/null
}
CROP_EXIT=7 check failed 1 '.status=="NO-GO" and .checks.crop.exit==7 and .reason=="crop"'
WORKER_PIN=2 check mismatch 1 '.status=="NO-GO" and .reason=="worker executable digest mismatch"'
PILOT_PROJECT='' check blocked 2 '.status=="BLOCKED" and .local=="PASS"'
PILOT_MANIFEST_SHA256=bad check untrusted 1 '.status=="NO-GO" and .reason=="untrusted backup manifest"'
check 'private evidence' 0 '.status=="GO" and .contract=="expected" and .checks["private-restore"].exit==0'
[[ $(stat -c %a '../private evidence') == 700 ]]
if bash "$pilot" '../private evidence' build 2>/dev/null; then exit 1; fi
