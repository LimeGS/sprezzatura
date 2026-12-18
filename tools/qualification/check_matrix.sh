#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 || -z $1 ]]; then
    echo "usage: bash tools/qualification/check_matrix.sh EVIDENCE_DIR" >&2
    exit 1
fi
unset CDPATH
folder=$1
if [[ $folder != /* ]]; then folder=$PWD/$folder; fi
cd -- "$(dirname -- "$0")/../.."
make -s -j1 -f tools/qualification/matrix.mk BUILD=build/matrix
head=$(git rev-parse --verify HEAD)
core=$(bash tools/repo/sources.sh --core-tree "$head")
engine=$(git rev-parse --verify "$head:engine")
application=$(git rev-parse --verify "$head:apps/native")
studio=$(git rev-parse --verify "$head:studio")
exec build/matrix/check_matrix "$folder" "$head" "$core" "$engine" "$application" "$studio"
