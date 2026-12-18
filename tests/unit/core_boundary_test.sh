#!/usr/bin/env bash
# Run the historical AST check against the CLI it reviewed, including its nested imports.
set -euo pipefail
unset TAR_OPTIONS
outside=$(git ls-files '*.py' ':!python/sprezzatura/**' ':!studio/**')
[[ -z $outside ]] || { echo "Python outside the SDK or Studio: $outside" >&2; exit 1; }
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
git --no-replace-objects archive d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2 \
    components/cli/{src,tools,tests,examples} components/core/pyproject.toml \
    tests/unit/core_boundary_test.py | tar -xf - -C "$work"
test -s "$work/components/cli/src/winding_field/__init__.py"
"${1:-python3.12}" -IB -m unittest discover -s "$work/tests/unit" -p core_boundary_test.py
