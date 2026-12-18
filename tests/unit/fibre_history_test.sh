#!/usr/bin/env bash
set -euo pipefail
source tests/unit/ci_test_helpers.sh
runner=tools/oracles/fibre.sh
mock probe <<'SH'
[[ $# == 3 && $1 == -IB && $3 == 'test worker' && -z $CUDA_VISIBLE_DEVICES ]]
git cat-file blob c5ec3d119280508e00774d982c7fabbbadad0b45:tests/integration/pinned_fibre_oracle.py | cmp - "$2"
git cat-file -e 687bfcb71b727a7bbeebcb068a753fac7977725f:_vendor/qual_model.py
echo "$2"
exit 7
SH
expect 7 '' bash "$runner" probe 'test worker'
[[ ! -e $(<"$work/stdout") ]]
mkdir -p "$work/checkout/tools/oracles"
git init -q "$work/checkout"
cp "$runner" "$work/checkout/$runner"
expect 128 '' bash "$work/checkout/$runner" probe worker
