# shellcheck shell=bash
# Shared setup for the offline CI checks. Run each test from the repository root.
set -Eeuo pipefail
work=$(mktemp -d)
work=$(cd "$work" && pwd -P)
trap 'rm -rf -- "$work"' EXIT
trap 'echo "$0:$LINENO: $BASH_COMMAND failed" >&2' ERR
mkdir "$work/bin"
export PATH="$work/bin:$PATH" TMPDIR="$work"
# shellcheck disable=SC2034
python=${1:-${PYTHON:-python3.12}}

mock() {
    {
        echo '#!/bin/bash'
        echo 'set -eu'
        cat
    } > "$work/bin/$1"
    chmod 700 "$work/bin/$1"
}

expect() {
    local status=$1 message=$2 actual=0
    shift 2
    "$@" > "$work/stdout" 2> "$work/stderr" || actual=$?
    if [[ $actual != "$status" ]] || { [[ -n $message ]] && ! grep -Fq -- "$message" "$work/stderr"; }; then
        printf '%s: expected exit %s and %q, got %s: ' "$0" "$status" "$message" "$actual" >&2
        printf '%q ' "$@" >&2
        printf '\n' >&2
        cat "$work/stderr" >&2
        exit 1
    fi
}
