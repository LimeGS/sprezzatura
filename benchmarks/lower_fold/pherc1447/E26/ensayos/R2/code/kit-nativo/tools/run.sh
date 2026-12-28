#!/bin/sh
set -eu
if [ "$#" -lt 3 ]; then
    echo "Usage: sh run.sh plan|run|summarize /path/to/sprezzatura /path/to/out [extra arguments]" >&2
    exit 2
fi
action=$1
cli=$2
output=$3
shift 3
sparse=--sparse-ct
for param do
    case "$param" in --ct|--ct=*) sparse=;; esac
done
prefix=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
exec python "$prefix/fullrun.py" "$action" --cli "$cli" --out "$output" \
    --axis "$prefix/pherc1447_umbilicus_smooth.json" --axis-units um \
    --index "$prefix/field_wsm_fibres.zarr.chunk_minmax_v1.bin" \
    --h -1 --phase 0 --sheet-step 1.016 $sparse "$@"
