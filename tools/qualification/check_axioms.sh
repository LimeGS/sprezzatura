#!/usr/bin/env bash
# Run Lean's transitive axiom audit and validate its output without Python Core.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd -P)
lean=$root/components/core/lean-verification
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
c++ -std=c++20 -O2 -Wall -Wextra -Werror "$root/tools/qualification/axioms_check.cpp" -o "$work/check"
cd "$lean"
lake env lean WindingPilot/Audit.lean > "$work/audit.out" 2> "$work/audit.err"
"$work/check" "$lean" "$work/audit.out" "$work/audit.err"
