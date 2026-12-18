#!/usr/bin/env bash
# Execute the shipped Bash cells on a CPU Release build, without mounts, downloads or installs.
set -euo pipefail
cd "$(dirname "$0")/../.."
SPREZZATURA_BIN=$(realpath -e "${1:?pass the path to the built sprezzatura CLI}")
export SPREZZATURA_BIN CUDA_VISIBLE_DEVICES='' SPREZZATURA_NVML='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p build
root=$PWD
scratch=$(mktemp -d "$root/build/notebook checks.XXXXXXXX")
trap 'rm -rf "$scratch"' EXIT
ln -s "$root/notebooks" "$root/engine" "$scratch/"
cd "$scratch"

cell() {
    jq -er --arg id "$1" '.cells[] | select(.id==$id and .cell_type=="code") |
        .source | join("") | select(startswith("%%bash\n")) | .[7:]' "$book" | bash
}
settings() {
    local setting
    for setting; do
        grep -q "^${setting%%=*}=" "$state.params"
        sed -i "\|^${setting%%=*}=|d" "$state.params"
        echo "$setting" >> "$state.params"
    done
}
reject() {
    if cell "$1" >failure.log 2>&1; then echo "Unexpected success: $1" >&2; exit 1; fi
    grep -F "$2" failure.log || { cat failure.log; exit 1; }
}
audit() {
    cell prep-plan
    work=$(< "$state.work")
    cell run-inference-solve
    cell audit-and-plot
    jq -e '.support_checked==true and .physical_acceptance==false' "$work/audit-result.json"
}
volume() {
    local ct=$work/ct.npy
    settings SYNTHETIC_SMOKE=false USE_FIBRES=false OBSERVATIONS=ct CT_SUBPATH="${ct#"$run"/}" \
        LEVEL_SPACING_UM=1 FIELD_SPACING_UM=1 SLAB_CELLS=2 GLOBAL_SWEEPS=8 OFFSETS_UM=-1,0,1
    audit
    settings FIELD_SPACING_UM=2
    reject prep-plan 'equal field and CT spacing'
    local tile=$run/test.npz manifest=$run/winding_tiles.json
    (cd "$run"; "$scratch/build/notebooks/fixtures" winding 2; zip -q test.npz ./*.npy)
    jq -n --arg sha "$(sha256sum < "$tile" | cut -c1-64)" '
        {schema:"winding-tiles-v1",frame:"PHerc0175A/20250521115057",spacing_xyz:[2,2,2],voxel_um:2,tile_signs:[1],
         tiles:[{id:"linear",origin_xyz:[0,0,0],shape_zyx:[4,6,32],path:"test.npz",sha256:$sha}]}' > "$manifest"
    local pin
    pin=$(sha256sum < "$manifest" | cut -c1-64)
    settings OBSERVATIONS=winding-import MANIFEST_SUBPATH=winding_tiles.json MANIFEST_SHA256="$pin" \
        IMPORT_CT_SHA256="$(sha256sum < "$ct" | cut -c1-64)"
    audit
    "$SPREZZATURA_BIN" inspect --source "$(jq -er .field.path "$work/verified.json")" | jq -e '.shape==[4,6,32]'
    jq -e --arg pin "$pin" '.winding_manifest.sha256==$pin and (has("ct")|not)' "$work/source.json"
    settings IMPORT_CT_SHA256="$(printf '%064d' 0)"
    reject run-inference-solve 'trusted digest'
    [[ ! -e $work/verified.json ]]
    settings IMPORT_CT_SHA256="$(sha256sum < "$ct" | cut -c1-64)" MANIFEST_SHA256="$(printf '%064d' 0)"
    reject run-inference-solve 'trusted digest'
    [[ ! -e $work/verified.json ]]
}
sweeps() {
    local saved=$work/global_sweeps
    jq -e '.windows==2 and .sweeps<8' "$work/check.json"
    [[ -f $saved/$(jq -er .field "$work/check.json") ]]
    settings SYNTHETIC_SMOKE=false SOLVE_RECIPE="${work#"$run"/}/prep_grid/complete/solve.json" GLOBAL_SWEEPS=0
    reject run-scroll-tiles-and-merge 'Paused in'
    local previous=$run/field/global-sweeps-000
    [[ -d $previous && ! -e $previous/complete/receipt.json && ! -e $(< "$state.work")/check.json ]]
    settings GLOBAL_SWEEPS=8
    cell run-scroll-tiles-and-merge
    [[ -s $previous/complete/receipt.json ]]
}
for book in notebooks/*/*.ipynb; do
    echo "Checking $book"
    name=${book##*/}
    state=build/notebooks/${book:10:2}-${name:1:1}
    cell params
    settings DRIVE_ROOT="$scratch/runs" SYNTHETIC_SMOKE=true
    cell bootstrap
    run=$scratch/runs/PHerc0175A/20250521115057
    mapfile -t stages < <(jq -r '[.cells[]|select(.cell_type=="code")|.id][2:][]' "$book")
    ((${#stages[@]} > 0))
    for id in "${stages[@]}"; do cell "$id"; done
    work=$(< "$state.work")
    case $name in
        01_full_scroll*)
            jq -e '.support_checked==true and .physical_acceptance==false' "$work/audit-result.json"
            [[ -s $work/0001.png && -s $work/mask.png && -s $work/field.png ]]
            volume ;;
        01_prepare_observations*)
            settings SYNTHETIC_SMOKE=false OBSERVATION_SOURCE=observations
            cell prepare-all-modes | tail -1 | jq -e '.status=="PAUSED" and .sweeps==0 and .pair_rows==2'
            cell inspect-prepared ;;
        02_coarse_and_fine*)
            awk 'NR>1{if($5!="true") exit 1} END{if(NR!=6) exit 1}' "$work/comparison.txt" ;;
        02_render_tifxyz*) [[ -s $work/0001.png && -d $work/query_out ]] ;;
        03_scroll_tiles*) sweeps ;;
    esac
done
