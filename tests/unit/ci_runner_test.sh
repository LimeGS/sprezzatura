#!/usr/bin/env bash
set -eu
source tests/unit/ci_test_helpers.sh
export RUNNER_TEMP=$work GUARD=$PWD/tools/ci/ci_runner.sh
guard=(bash -c 'source "$GUARD"; "$@"' runner-test)
group=$work/user.slice/user-1001.slice
mkdir -p "$group"
echo '400000 100000' > "$group/cpu.max"
echo $((8 << 30)) > "$group/memory.max"
echo 0 > "$group/memory.swap.max"
"${guard[@]}" check_slice "$group"
for unit in runner.service user@1001.service/app.slice/docker.service; do
    "${guard[@]}" check_member "0::/user.slice/user-1001.slice/$unit" 1001
done
for member in 0::/system.slice/runner.service 0::/user.slice/user-10012.slice/docker.service 1::/; do
    expect 1 outside "${guard[@]}" check_member "$member" 1001
done

reject_limit() {
    local key=$1 value original
    shift
    original=$(<"$group/$key")
    for value in "$@"; do
        printf '%s' "$value" > "$group/$key"
        expect 1 'Runner check failed' "${guard[@]}" check_slice "$group"
    done
    rm "$group/$key"
    expect 1 "$key" "${guard[@]}" check_slice "$group"
    echo "$original" > "$group/$key"
}
reject_limit cpu.max 'max 100000' '400001 100000' '123 0' '0 100000' \
    '18446744073709551617 100000' $'1 1\n2 2'
reject_limit memory.max $(((8 << 30) + 1)) 0 max
reject_limit memory.swap.max 1 max
"${guard[@]}" check_slice "$group"

identity=("${guard[@]}" check_identity)
expect 1 unprivileged "${identity[@]}" other 1001 '' "$work/missing"
expect 1 unprivileged "${identity[@]}" gpu-1 0 '' "$work/missing"
for groups in docker sudo 'staff docker staff'; do
    expect 1 unprivileged "${identity[@]}" gpu-1 1001 "$groups" "$work/missing"
done
"${identity[@]}" gpu-1 1001 '' "$work/missing"
expect 1 socket "${identity[@]}" gpu-1 1001 '' "$work"
disk=(bash -c 'source "$GUARD"; df() { echo "$FREE"; }; check_disk "$RUNNER_TEMP"')
expect 0 '' env FREE=$((30 << 30)) "${disk[@]}"
expect 1 '30 GiB' env FREE=$(((30 << 30) - 1)) "${disk[@]}"
expect 1 '30 GiB' env FREE=unknown "${disk[@]}"

peer=(bash -c 'source "$GUARD"; peer_credentials() { echo "$PEER"; }; check_peer docker.sock 1001')
member=0::/user.slice/user-1001.slice/docker.service
expect 1 'another user' env PEER="0 $member" "${peer[@]}"
expect 1 outside env PEER='1001 0::/system.slice/docker.service' "${peer[@]}"
expect 0 '' env PEER="1001 $member" "${peer[@]}"
if [[ $OSTYPE == linux* ]]; then
    # Use an empty, private Unix listener. Git signals readiness before accepting clients.
    (
        cd "$work"
        coproc CACHE { exec git credential-cache--daemon /proc/self/cwd/peer.sock; }
        pid=$CACHE_PID
        trap 'kill "$pid"; wait "$pid" || :' EXIT
        read -r ready <&"${CACHE[0]}"
        [[ $ready == ok ]]
        "${guard[@]}" peer_credentials peer.sock > peer
        diff -u <(echo "$EUID $(head -n1 /proc/self/cgroup)") peer
    )
fi

mock docker <<'SH'
[[ ! -v DOCKER_CONTEXT && ! -v DOCKER_TLS_VERIFY && ! -v DOCKER_CERT_PATH ]]
if [[ $# == 0 ]]; then echo "$DOCKER_HOST"; exit; fi
[[ $1 == --host && $2 == unix:///run/user/1001/docker.sock &&
   $3 == info && $4 == --format && $5 == *'eq . "name=rootless"'* ]]
echo "$REPLY_TEST"
SH
export GITHUB_ENV=$work/env GITHUB_PATH=$work/path
configure=(bash -c 'source "$GUARD"; check_peer() { :; }; configure_docker 1001')
expect 1 rootless env REPLY_TEST=seccomp "${configure[@]}"
[[ ! -e $GITHUB_ENV && ! -e $GITHUB_PATH ]]
expect 0 '' env REPLY_TEST=rootless DOCKER_CONTEXT=other DOCKER_TLS_VERIFY=1 DOCKER_CERT_PATH=other "${configure[@]}"
host=unix:///run/user/1001/docker.sock
diff -u <(echo "DOCKER_HOST=$host") "$GITHUB_ENV"
diff -u <(echo "$work/ci-bin") "$GITHUB_PATH"
env -i PATH="$(<"$GITHUB_PATH")" docker > "$work/host"
diff -u <(echo "$host") "$work/host"

# Exercise the Linux x86-64 scratch image through its real parity command.
if [[ $OSTYPE != linux* || $(uname -m) != x86_64 ]]; then
    echo 'Scratch image checks require the Linux x86-64 loader' >&2
    exit 0
fi
mkdir "$work/source libs" "$work/staged"
for name in libc.so.6 libcrypto.so.3 libstdc++.so.6; do
    echo "$name" > "$work/source libs/$name"
    printf '\t%s => %s (0x2350)\n' "$name" "$work/source libs/$name" >> "$work/list"
done
stage=(bash -c 'source "$1"; stage_libraries "$2"' test tools/qualification/bare_runtime.sh "$work/staged")
for mapping in '(0x00007306086df000)' 'linux-vdso.so.1 (0x2350)'; do
    expect 0 '' "${stage[@]}" <<< "$mapping"$'\n'"$(<"$work/list")"
    diff -r "$work/source libs" "$work/staged"
done
for entry in 'libcuda.so.1 => /lib/libcuda.so.1' 'libm.so.6 => not found' '(unknown)' \
             'libc.so.6 => /duplicate' 'libz.so.1 => relative'; do
    expect 1 'unexpected CPU runtime dependency' "${stage[@]}" <<< "$(<"$work/list")"$'\n'"$entry"
done
expect 1 'incomplete CPU runtime dependency list' "${stage[@]}" <<< '(0x2350)'

export FIXTURE_PLAN='{"backend":"cpu","precision":"float64","method":"multiplicative-schwarz",
    "problem_sha256":"baa28a3e522376b69eacffa50bd6fdd33c982805459b62656e8b987fc2824bb7",
    "nodes":12,"rows":23,"rtol":1e-12,"block_size":4,"blocks":3}'
# The loader stages a real ELF. Stop the SDK solve after the container has been removed.
c++ -std=c++20 -x c++ - -Wl,--no-as-needed -lcrypto -lstdc++ -o "$work/solver" <<'CPP'
#include <cstdio>
#include <cstdlib>
#include <cstring>
int main(int argc, char** argv) {
    if (argc != 5 || std::strcmp(argv[3], "inspect")) return 91;
    std::puts(std::getenv("FIXTURE_PLAN"));
}
CPP
mock docker <<'SH'
problem=("$TMPDIR"/tmp*/problem.rows)
output=${problem[0]%/*}/output
log=$TMPDIR/calls
case $1 in
    info) printf '["name=%s"]\n' "$SECURITY" ;;
    build)
        [[ $2 == --network=none && -x root/sprezzatura-native ]]
        [[ -f root/lib64/ld-linux-x86-64.so.2 && -f root/lib/x86_64-linux-gnu/libcrypto.so.3 ]]
        if [[ $SECURITY == rootless ]]; then
            [[ $(<root/problem.rows) == "$(<"${problem[0]}")" ]]
        else
            [[ ! -e root/problem.rows ]]
        fi
        echo "$4" > "$TMPDIR/tag" ;;
    create)
        [[ $* == "create --network=none --volume /output $(<"$TMPDIR/tag")" ]]
        echo create >> "$log"
        echo holder ;;
    run)
        [[ " $* " == *" --user=$EXPECTED_USER "* ]]
        for flag in --rm --pull=never --network=none --read-only --cap-drop=ALL \
            --security-opt=no-new-privileges --tmpfs=/tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777; do
            [[ " $* " == *" $flag "* ]]
        done
        mounts=()
        for arg in "$@"; do
            case $arg in --mount*|--volume*) mounts+=("$arg") ;; esac
        done
        if [[ $SECURITY == rootless ]]; then
            [[ ${#mounts[@]} == 1 && ${mounts[0]} == --volumes-from=holder:rw ]]
        else
            [[ ${#mounts[@]} == 2 &&
               ${mounts[0]} == "--mount=type=bind,src=${problem[0]},dst=/problem.rows,readonly" &&
               ${mounts[1]} == "--mount=type=bind,src=$output,dst=/output" ]]
        fi
        case " $* " in
            *' plan '*|*' inspect '*) echo "$FIXTURE_PLAN" ;;
            *' solve '*)
                echo solve >> "$log"
                if [[ $FAIL == solve ]]; then exit 19; fi
                echo '{"iterations":2,"converged":false}' ;;
            *' resume-to '*) : > "$TMPDIR/resumed"; echo '{"converged":true}' ;;
            *' verify '*)
                if [[ -e $TMPDIR/resumed ]]; then echo '{"converged":true}'
                else echo '{"iterations":2,"converged":false}'; exit 2; fi ;;
            *) exit 93 ;;
        esac ;;
    cp)
        [[ $# == 3 && $2 == holder:/output/. && $3 == "$output" ]]
        echo cp >> "$log"
        if [[ $FAIL == cp ]]; then exit 20; fi ;;
    rm) [[ $* == 'rm --volumes holder' ]]; echo rm >> "$log" ;;
    image) [[ $* == "image rm $(<"$TMPDIR/tag")" ]]; echo image >> "$log" ;;
    *) exit 94 ;;
esac
SH
parity=(env PATH="$work/bin" PYTHONPATH="$PWD/python/sprezzatura/src" "$(command -v "$python")"
    -B python/sprezzatura/tests/runtime_parity.py "$work/solver")
for failure in none solve cp; do
    rm -f "$work/calls" "$work/resumed"
    message='solve exited 91'
    calls=(create solve cp rm image)
    if [[ $failure == solve ]]; then message='solve exited 19'; calls=(create solve rm image); fi
    if [[ $failure == cp ]]; then message='exit status 20'; fi
    expect 1 "$message" env SECURITY=rootless EXPECTED_USER=0:0 FAIL="$failure" "${parity[@]}"
    diff -u <(printf '%s\n' "${calls[@]}") "$work/calls"
done
rm -f "$work/calls" "$work/resumed"
user=$(id -u):$(id -g)
if [[ $user == 0:0 ]]; then
    user=0:123
    parity=(setpriv --regid=123 --clear-groups "${parity[@]}")
fi
expect 1 'solve exited 91' env SECURITY=seccomp EXPECTED_USER="$user" FAIL=none "${parity[@]}"
diff -u <(printf 'solve\nimage\n') "$work/calls"
