#!/usr/bin/env bash
# Verify the self-hosted runner before building or installing anything.
set -euo pipefail

fail() {
    echo "Runner check failed ($*). See docs/migration/ci-runner.md" >&2
    exit 1
}

check_identity() {
    local name=$1 uid=$2 groups=$3 socket=$4
    [[ $name == gpu-1 && $uid != 0 && " $groups " != *" docker "* && " $groups " != *" sudo "* ]] ||
        fail "expected gpu-1 and a dedicated unprivileged account"
    [[ ! -w $socket ]] || fail "runner can access the system Docker socket"
}

check_member() {
    [[ $1 == "0::/user.slice/user-$2.slice/"* ]] || fail "process outside user-$2.slice on cgroup v2"
}

check_slice() {
    local group=$1 cpu memory swap quota period
    cpu=$(<"$group/cpu.max")
    memory=$(<"$group/memory.max")
    swap=$(<"$group/memory.swap.max")
    # Bound decimal operands before Bash arithmetic, including the product.
    [[ $cpu =~ ^([1-9][0-9]{0,17})[[:blank:]]+([1-9][0-9]{0,17})$ ]] ||
        fail "invalid CPU quota"
    quota=${BASH_REMATCH[1]}
    period=${BASH_REMATCH[2]}
    ((quota <= 4 * period)) || fail "set CPUQuota=400% on the user slice"
    [[ $memory =~ ^[1-9][0-9]{0,9}$ ]] && ((memory <= 8 << 30)) ||
        fail "set MemoryMax=8G on the user slice"
    [[ $swap == 0 ]] || fail "set MemorySwapMax=0 on the user slice"
}

check_disk() {
    local free
    free=$(LC_ALL=C df -B1 --output=avail -- "$1" | tail -n 1)
    [[ $free =~ ^[[:blank:]]*([0-9]{1,18})$ ]] && ((10#${BASH_REMATCH[1]} >= 30 << 30)) ||
        fail "need at least 30 GiB free on $1"
}

peer_credentials() (
    local tmp
    tmp=$(mktemp -d "$RUNNER_TEMP/peer.XXXXXXXX") || exit 1
    trap 'rm -rf -- "$tmp"' EXIT
    c++ -std=c++20 "$(dirname "${BASH_SOURCE[0]}")/runner_peer.cpp" -o "$tmp/peer" || exit 1
    "$tmp/peer" "$1"
)

check_peer() {
    local peer
    peer=$(peer_credentials "$1")
    [[ ${peer%% *} == "$2" ]] || fail "Docker socket belongs to another user"
    check_member "${peer#* }" "$2"
}

configure_docker() {
    local path="/run/user/$1/docker.sock" docker info directory="$RUNNER_TEMP/ci-bin"
    local host="unix://$path"
    check_peer "$path" "$1"
    docker=$(type -P docker) || fail "install the Docker CLI and Compose plugin"
    [[ $docker == /* ]] || fail "expected an absolute path to Docker"
    unset DOCKER_CONTEXT DOCKER_TLS_VERIFY DOCKER_CERT_PATH
    info=$(timeout -s KILL 30 "$docker" --host "$host" info --format \
        '{{range .SecurityOptions}}{{if eq . "name=rootless"}}rootless{{end}}{{end}}')
    [[ $info == rootless ]] || fail "expected rootless Docker"

    # Studio retains only PATH and a disposable HOME.
    [[ $directory == /* && $directory != *[$'\r\n:']* ]] || fail "unsafe runner path"
    mkdir -m 700 -- "$directory"
    {
        echo '#!/bin/bash'
        echo 'unset DOCKER_CONTEXT DOCKER_TLS_VERIFY DOCKER_CERT_PATH'
        printf 'export DOCKER_HOST=%q\nexec %q "$@"\n' "$host" "$docker"
    } > "$directory/docker"
    chmod 700 "$directory/docker"
    printf '%s\n' "$directory" >> "${GITHUB_PATH:?}"
    printf 'DOCKER_HOST=%s\n' "$host" >> "${GITHUB_ENV:?}"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    [[ $# == 0 || ( $# == 1 && $1 == --docker ) ]] || fail "usage: ci_runner.sh [--docker]"
    groups=$(id -Gn)
    check_identity "${RUNNER_NAME:?}" "$EUID" "$groups" /var/run/docker.sock
    check_member "$(< /proc/self/cgroup)" "$EUID"
    group="/sys/fs/cgroup/user.slice/user-$EUID.slice"
    check_slice "$group"
    check_disk "${GITHUB_WORKSPACE:?}"
    check_disk "${RUNNER_TEMP:?}"
    if [[ $# == 1 ]]; then configure_docker "$EUID"; fi
    echo "Verified $group, CPU and memory limits, and disk space"
fi
