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
lib=${SPREZZATURA_BIN%/*}
"${CXX:-c++}" -std=c++20 -O2 -Wall -Wextra -Werror -Iengine/include -Inotebooks \
    "$root/tests/integration/track_3d.cpp" "$lib/engine/src/workflow/libwf_workflow.a" "$lib/libwf_cpu.a" \
    -lz -lcrypto -ldl -lpng -ltiff -lsqlite3 -pthread -o track-cases
./track-cases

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
        SOLVER_DEVICE=cpu MODEL_DEVICE=cpu COMPACT_WHOLE_SCROLL=false SHEET_LOCK=false \
        LEVEL_SPACING_UM=1 FIELD_SPACING_UM=1 SLAB_CELLS=2 GLOBAL_SWEEPS=8 OFFSETS_UM=-1,0,1
    audit
    settings FIELD_SPACING_UM=2
    reject prep-plan 'equal field and CT spacing'
    local tile=$run/test.npz manifest=$run/winding_tiles.json
    (cd "$run"; "$scratch/build/notebooks/fixtures" winding 2; zip -q test.npz ./*.npy)
    jq -n --arg sha "$(sha256sum < "$tile" | cut -c1-64)" --arg frame "$scroll/$scan" '
        {schema:"winding-tiles-v1",frame:$frame,spacing_xyz:[2,2,2],voxel_um:2,tile_signs:[1],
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
    settings OBSERVATIONS=unknown IMPORT_CT_SHA256="$(printf '%064d' 0)"
    reject run-inference-solve 'Unknown observation mode'
    [[ ! -e $work/verified.json ]]
    settings OBSERVATIONS=winding-import IMPORT_CT_SHA256="$(sha256sum < "$ct" | cut -c1-64)" MANIFEST_SHA256="$pin"
    fibres
}
fibres() (
    # Substitute just the model prediction. Run the native pair importer, solve and verification.
    export CLI=$SPREZZATURA_BIN
    mkdir mock
    export SPREZZATURA_BIN=$scratch/mock/sprezzatura
    touch mock/sprezzatura-nn
    cat > "$SPREZZATURA_BIN" <<'MOCK'
#!/usr/bin/env bash
set -eu
if [[ $1 != fibres ]]; then exec "$CLI" "$@"; fi
mkdir fibres
# One SPZPAIR1 row: (2,2,2) and (2,4,2), weight 1, tag 0, little endian.
printf 'SPZPAIR1\0\0\0@\0\0\0@\0\0\0@\0\0\0@\0\0\200@\0\0\0@\0\0\200\077\0\0\0\0' > fibres/pairs.bin
jq --arg cfg "$(sha256sum < fibres.json | cut -c1-64)" --arg bin "$(sha256sum < "$0" | cut -c1-64)" '
    {schema:"sprezzatura-fibres-receipt-v1",status:"TRACED",ct,spacing_xyz,worker_exit:"clean",
     config_sha256:$cfg,binary_sha256:$bin,checkpoint_sha256:env.SPREZZATURA_NN_CHECKPOINT_SHA256,
     lo_zyx:[0,0,0],shape_zyx:[8,12,64],pairs_bytes:40}' fibres.json > fibres/fibres.json
echo '{"status":"TRACED","pairs":"fibres/pairs.bin"}'
MOCK
    chmod +x "$SPREZZATURA_BIN"
    echo synthetic > "$run/models/fibre-unet.pt"
    settings USE_FIBRES=true SPREZZATURA_FIBRES_SHA256="$(sha256sum < "$run/models/fibre-unet.pt" | cut -c1-64)"
    cell bootstrap
    cell prep-plan
    work=$(< "$state.work")
    SWEEP_TARGET=0 reject run-inference-solve 'Incomplete volume'
    jq -e '.status=="PAUSED"' "$work/result.json"
    cp "$work/fibres/pairs.bin" original.bin
    printf X | dd of="$work/fibres/pairs.bin" bs=1 seek=9 conv=notrunc status=none
    reject run-inference-solve 'Input changed at source.json'
    cp original.bin "$work/fibres/pairs.bin"
    echo changed >> "$run/models/fibre-unet.pt"
    reject run-inference-solve 'Untrusted fibre checkpoint'
    echo synthetic > "$run/models/fibre-unet.pt"
    cell run-inference-solve
    jq -e '.global_converged and .stencil_rows==1' "$work/check.json"
    cell audit-and-plot
)
prepared() (
    cd "$(< "$state.work")"
    local rows=spill_build_out/prepare/data/problem.rows
    jq -e --slurpfile base base.json 'del(.solver)==$base[0]' spill_prepare.json
    [[ $(head -2 "$rows") == $'WFROWS1 12 16 48 1 26114\n0 1' ]]
    [[ $(tail -2 "$rows") == $'7 0 2 0 1 1 -1\n7 0 2 10 1 11 -1' ]]
    "$SPREZZATURA_BIN" resume --output resident_prepare_out --until field | jq -e '.result.converged'
    "$SPREZZATURA_BIN" prepared resume --output spill_build_out --until field --iterations 500 | jq -e '.result.converged'
    for mode in resident_prepare_out spill_build_out; do
        "$SPREZZATURA_BIN" verify --output "$mode" | jq -e '.status=="COMPLETE"'
        cmp observed.npy "$mode/field/data/observed.npy"
    done
    "$scratch/build/notebooks/fixtures" compare-fields {resident_prepare_out,spill_build_out}/field/data/field.npy
)
ranges() {
    cp "$work/field.npy" "$run/field/corrected.npy"
    jq --arg work "$work" --arg corrected "$run/field/corrected.npy" '{field:($work+"/field.npy"),corrected_field:$corrected,mask:($work+"/mask.npy"),
        origin_xyz_um:[10,20,30],spacing_xyz_um:[2,2,3],geometry_sheet_step:2,
        umbilicus:[[42,52,30],[42,52,42]]}' "$work/input.json" > "$run/field/calibration.json"
    "$SPREZZATURA_BIN" calibrate-spiral --config "$run/field/calibration.json" --output "$run/field/calibration"
    settings SYNTHETIC_SMOKE=false
    cell run-ranges-and-turns
    jq -e --arg corrected "$run/field/corrected.npy" '.field.path==$corrected' "$(< "$state.work")/input.json"
    jq -e --arg hash "$(sha256sum < "$work/mask.npy" | cut -c1-64)" '
        .recipe.mask_sha256==$hash and .recipe.spacing_xyz==[2,2,3] and .recipe.origin_xyz==[10,20,30]
        and .faces>0 and .node_states.unsupported>0' \
        "$(< "$state.work")/range_joined/RANGE.json"
}
render() {
    local cal=$run/field/calibration.json mask=$run/field/support.npy corrected=$run/field/render-corrected.npy
    settings SYNTHETIC_SMOKE=false PITCH_UM=1.25
    jq 'del(.mask)' "$work/calibration.json" > "$cal"
    reject run-render-sheets-uvw-guide 'Expected calibrated geometry and field support'
    cp "$(jq -er .field "$work/calibration.json")" "$corrected"
    cp "$(jq -er .mask "$work/calibration.json")" "$mask"
    local nodes
    nodes=$(jq -er '.grid.shape_zyx | .[0]*.[1]*.[2]' "$work/sheets.json")
    [[ $(tail -c "$nodes" "$mask" | tr -d '\001' | wc -c) == 0 ]]
    # A missing corner is outside the selected sheets. Restoring it must invalidate the audit.
    printf '\0' | dd of="$mask" bs=1 seek="$(($(stat -c%s "$mask")-1))" conv=notrunc status=none
    jq --arg mask "$mask" --arg corrected "$corrected" '.mask=$mask | .corrected_field=$corrected |
        .origin_xyz_um=[10,20,30] | .ct_origin_xyz_um=[9,19,29] | .ct_spacing_xyz_um=[2,3,4] |
        .geometry_sheet_step=2' "$work/calibration.json" > "$cal"
    cell run-render-sheets-uvw-guide
    local out
    out=$(< "$state.work")
    jq -e --arg corrected "$corrected" --arg field_sha "$(sha256sum < "$corrected" | cut -c1-64)" \
        --arg mask_sha "$(sha256sum < "$mask" | cut -c1-64)" \
        --slurpfile sheet "$out/sheets_out/sheet-0000/RUN.json" '
        .grid.spacing_xyz==[1.5,2.75,3.75] and .grid.origin_xyz==[10,20,30] and .sheet_step==2
        and .ct_grid.spacing_xyz==[2,3,4] and .surface.pitch_um==1.25
        and .field.path==$corrected and .field.sha256==$field_sha and $sheet[0].recipe.field.sha256==$field_sha
        and .mask.sha256==$mask_sha and $sheet[0].recipe.mask.sha256==$mask_sha' "$out/sheets.json"
    jq -e --arg corrected "$corrected" --arg mask "$mask" '.ct_origin_xyz_um==[9,19,29] and .ct_spacing_xyz_um==[2,3,4]
        and .mask==$mask and .field==$corrected' "$out/guide.json"
    ln -s "$out" "$run/exports/render"
}
support() {
    settings SYNTHETIC_SMOKE=false
    cell run-audits-pyramid-atlas
    local audit sheets=$run/exports/render/sheets.json mask field=$run/field/render-corrected.npy
    audit=$(< "$state.work")
    jq -e --slurpfile sheet "$sheets" '.support_checked and .unobserved_vertices==0
        and .input_sha256.field==$sheet[0].field.sha256
        and .input_sha256.mask==$sheet[0].mask.sha256' "$audit/audit_out/AUDIT.json"
    # Replace one supported float64 voxel at X=30, beyond both rendered sheets.
    cp "$field" original-field.npy
    printf '\0\0\0\0\0\0\360\077' | dd of="$field" bs=1 seek="$(($(stat -c%s "$field")-16))" conv=notrunc status=none
    if cmp -s original-field.npy "$field"; then exit 1; fi
    reject run-audits-pyramid-atlas 'source digest differs'
    cp original-field.npy "$field"
    mask=$(jq -er .mask.path "$sheets")
    # Substitute all ones without changing the shape or file size.
    printf '\1' | dd of="$mask" bs=1 seek="$(($(stat -c%s "$mask")-1))" conv=notrunc status=none
    reject run-audits-pyramid-atlas 'source digest differs'
    cp "$sheets" original-sheets.json
    jq --arg hash "$(sha256sum < "$mask" | cut -c1-64)" '.mask.sha256=$hash' original-sheets.json > "$sheets"
    reject run-audits-pyramid-atlas 'Render recipe changed'
    cp original-sheets.json "$sheets"
    # Test geometric support independently, with a matching digest for the new hole.
    local shape
    shape=$("$SPREZZATURA_BIN" inspect --source "$mask" | jq -er '.shape|@tsv')
    local z y x
    read -r z y x <<< "$shape"
    dd if=/dev/zero of="$mask" bs=1 count="$x" seek="$(($(stat -c%s "$mask")-z*y*x+(z/2*y+y/2)*x))" conv=notrunc status=none
    jq --arg hash "$(sha256sum < "$mask" | cut -c1-64)" '.mask.sha256=$hash' "$audit/audit.json" > hole.json
    if "$SPREZZATURA_BIN" audit-surface --config hole.json --output hole >failure.log 2>&1; then exit 1; fi
    grep -F 'insufficient observed field support' failure.log
}
cache_checks() (
    unset SPREZZATURA_BIN
    git() { echo abcdef123456; }
    nvidia-smi() { return 1; }
    apt-get() { exit 91; }
    cmake() { exit 92; }
    export -f git nvidia-smi apt-get cmake
    local key
    key=abcdef123456-$(uname -m)-cpu-OFF
    local cache=$scratch/runs/_cache/bin/$key build=$scratch/build/colab-$key
    local files=(sprezzatura sprezzatura-native sprezzatura-nn fixtures libsprezzatura.so libwf_{ct,solver,geometry,qual}.so)
    mkdir -p "$cache"
    (
        cd "$cache"
        touch "${files[@]}"
        printf '#!/bin/bash\necho ran >> "$DRIVE_ROOT/marker"\n' > sprezzatura
        sha256sum -- "${files[@]}" > SHA256SUMS
    )
    SPREZZATURA_CACHE_SHA256=$(sha256sum < "$cache/SHA256SUMS" | cut -c1-64)
    export SPREZZATURA_CACHE_SHA256
    echo changed > "$cache/fixtures"
    (cd "$cache"; sha256sum -- "${files[@]}" > SHA256SUMS)
    reject bootstrap 'Untrusted Drive cache'
    [[ ! -e runs/marker ]]
    : > "$cache/fixtures"
    cell bootstrap
    [[ -f $build/.ready && $(< runs/marker) == ran ]]
    unset SPREZZATURA_CACHE_SHA256
    echo changed >> "$build/sprezzatura"
    reject bootstrap 'Untrusted local cache'
    reject run-flatten 'Runtime changed after setup'
    [[ $(< runs/marker) == ran ]]
)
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
joint() (
    local id=$1 joint_dir qc input relative
    settings MULTI_TURN=true
    if [[ $id == audit-and-plot ]]; then
        settings TURN_H=-1 Z_BAND_PLANES=10 Z_OVERLAP_PLANES=6
    else
        settings BUILD_PYRAMID=false
        # The first turn ends at column 160. Put the next column in a different tile.
        settings JOINT_TILE_SIDE=161
    fi
    cell extract-sheets
    work=$(< "$state.work")
    joint_dir=$work/$(cut -d' ' -f1 "$work/joint.current")
    cell "$id"
    qc=$(echo "$joint_dir"/quality.*)
    jq -e '.status=="NUMERICAL_CHECKS_PASSED" and .physical_acceptance==false and .zero_layer_round_trip
        and .cut.mode=="auto" and .cut.candidates==361 and .cut.selected_eligible
        and (.cut.positive_x_joins|length)==2 and all(.joins[]; .bend_samples>0 and .mean_min_support==1)
        and .extraction.adaptive_hv and .extraction.local_calibration and .extraction.require_mask==false
        and .extraction.accepted_probes>0 and .extraction.max_guide_correction_sheets>0
        and .extraction.max_guide_correction_sheets<=0.015 and .extraction.border_faces>0
        and (.turns|length)==3 and (.joins|length)==2 and all(.joins[]; .joined_rows==.common_rows and
          .joined_rows==.both_observed and .gaps_inside_span==0 and .duplicate_crossings==0 and .error_px_p95<0.02)' "$qc/audit-summary.json"
    [[ -s $(find "$qc" -name support.png -print -quit) ]]
    jq 'if .z_bands then .z_bands[1].accepted_probes=0 else .joint_checks.accepted_probes=0 end' "$joint_dir/atlas/SHEET-EXTRACT.json" > "$qc/no-pitch.json"
    jq -f notebooks/joint_quality.jq --slurpfile m "$joint_dir/sheets_manifest.json" \
        --slurpfile layout "$qc/layout.json" --slurpfile audits "$qc/tiles.json" "$qc/no-pitch.json" |
        jq -e '.status=="REVIEW_REQUIRED" and any(.issues[]; endswith("lacks supported CT pitch measurements"))'
    jq '.cut.selected_eligible=false' "$qc/layout.json" > "$qc/fallback.json"
    jq -f notebooks/joint_quality.jq --slurpfile m "$joint_dir/sheets_manifest.json" \
        --slurpfile layout "$qc/fallback.json" --slurpfile audits "$qc/tiles.json" "$joint_dir/atlas/SHEET-EXTRACT.json" |
        jq -e '.status=="REVIEW_REQUIRED" and .issues==["No eligible automatic cut"]'
    settings CUT_MODE=wrong
    reject "$id" 'Use auto or positive_x'
    settings CUT_MODE=positive_x
    cell "$id"
    local baseline
    baseline=$(find "$joint_dir" -name 'quality.*' -type d ! -path "$qc" -print -quit)
    jq -e '.cut.mode=="positive_x" and .cut.angle_deg==0 and .cut.candidates==1 and .zero_layer_round_trip' "$baseline/layout.json"
    for file in "$baseline"/*/piece_index.npy; do cmp "$file" "${file%/*}/turn_index.npy"; done
    settings TRACK_3D=bad
    reject "$id" 'Use TRACK_3D=true only'
    settings TRACK_3D=true TRACK_GUARD=bad
    reject "$id" 'Use a boolean TRACK_GUARD'
    settings TRACK_GUARD=true TRACK_CT_FLOOR=-1
    reject "$id" 'Use a nonnegative TRACK_CT_FLOOR'
    settings TRACK_CT_FLOOR=0 TRACK_RECOVER=bad
    reject "$id" 'Use a boolean TRACK_RECOVER'
    settings TRACK_RECOVER=true TRACK_RECOVER_LIMIT=0.1
    reject "$id" 'Use TRACK_RECOVER_LIMIT of 0.02 or 0.06'
    settings TRACK_RECOVER_LIMIT=0.02 TRACK_PAIR=bad
    reject "$id" 'Use a boolean TRACK_PAIR'
    settings TRACK_PAIR=true CT_FIRST=bad
    reject "$id" 'Use CT_FIRST=true only'
    settings CT_FIRST=true HYBRID=bad
    reject "$id" 'Use HYBRID=true only'
    settings HYBRID=true
    reject "$id" 'Joint quality limits exceeded'
    local traced
    traced=$(sed -n 's/^Joint audit: //p' failure.log)
    jq -e '.status=="REVIEW_REQUIRED" and .physical_acceptance==false and
         (.issues|index("Incomplete CT and fibre tracking")!=null) and
         (.tracking|.tracked>0 and .tracked<.covered and .v_anchors>0 and .h_anchors>0 and
         .tracked+.missing_path+.unusable_normal+.low_ct+.turn_conflict+.disagree+.broken_edge+.missing_family+.lost_path+.withheld==.covered and .guard==true and .recovery==true and .paired==true and .pair_added<=.recovered and .recovery_limit==0.02 and .recovered<=.tracked)' \
        "$traced/audit-summary.json"
    for file in xyz_um code ct anchors offset left right flat_ct flat_xyz_um flat_distortion recovered flags risk source_uv pair_centers pair_role pair_group pair_added; do [[ -s $traced/track_$file.npy ]]; done
    [[ -s $traced/track_risk.png && -s $traced/track_flat_distortion.png ]]
    jq -e '.material.physical_acceptance==false and .material.local<=.material.retained and
        .material.retained<=.material.mapped and .material.mapped<=.material.covered and
        .material.manifest_sha256==.tracking.manifest_sha256 and
        (.issues|index("Review experimental CT surfaces")!=null)' "$traced/audit-summary.json"
    [[ -s $traced/material/material_code.npy && -s $traced/material/track_flat_ct.npy ]]
    jq -e '.hybrid.physical_acceptance==false and .hybrid.baseline==.tracking.tracked and
        .hybrid.retained==(.hybrid.baseline+.hybrid.added) and .hybrid.added<=.hybrid.attached and
        .hybrid.manifest_sha256==.tracking.manifest_sha256 and
        (.issues|index("Review hybrid raster")!=null)' "$traced/audit-summary.json"
    for file in source fraction track_code track_flat_ct track_flat_xyz_um track_flat_distortion; do
        [[ -s $traced/hybrid/$file.npy ]]
    done
    settings TRACK_RECOVER=false CT_FIRST=false HYBRID=false
    reject "$id" 'Joint quality limits exceeded'
    local prior
    prior=$(sed -n 's/^Joint audit: //p' failure.log)
    jq -e --slurpfile p "$prior/tracking.json" '
      ($p[0].guard and ($p[0].recovery|not) and ($p[0].paired|not)) and .tracked==$p[0].tracked+.recovered and
      .manifest_sha256==$p[0].manifest_sha256' "$traced/tracking.json"
    [[ ! -e $prior/track_recovered.npy ]]
    settings TRACK_GUARD=false
    reject "$id" 'Joint quality limits exceeded'
    traced=$(sed -n 's/^Joint audit: //p' failure.log)
    jq -e '.tracking.guard==false and .tracking.withheld==0' "$traced/audit-summary.json"
    [[ ! -e $traced/track_flat_ct.npy ]]
    settings TRACK_3D=false
    # Check the original strict mode and its exact 12-row reference separately.
    settings JOINT_CONTINUOUS=false LOCAL_CALIBRATION=false ADAPTIVE_HV=false BORDER_WEIGHT=0 HV_WEIGHT=0.25
    cell extract-sheets
    work=$(< "$state.work")
    joint_dir=$work/$(cut -d' ' -f1 "$work/joint.current")
    cell "$id"
    qc=$(echo "$joint_dir"/quality.*)
    jq -e '.status=="NUMERICAL_CHECKS_PASSED" and .physical_acceptance==false and .zero_layer_round_trip
        and (.turns|length)==3 and (.joins|length)==2 and all(.joins[]; .joined_rows==12 and
        .duplicate_crossings==0 and .error_px_p95<0.02)' "$qc/audit-summary.json"
    if [[ $id == audit-and-plot ]]; then
        jq -e '(.bands|length)==2 and all(.joins[]; .from>.to)' "$qc/audit-summary.json"
        return
    fi
    jq -e '(.tiles|length)>1 and all(.joins[]; .from<.to)' "$qc/audit-summary.json"
    [[ -s $qc/tile_0000_0000/distortion.png && -s $qc/tile_0000_0001/seam_error_px.png ]]
    # Reject one missing crossing and a tile exactly at the distortion limit.
    jq '.joins[0].joined_rows-=1' "$qc/layout.json" > "$qc/missing.json"
    jq '.[0].distortion_p95=0.02' "$qc/tiles.json" > "$qc/limit.json"
    jq -f notebooks/joint_quality.jq --slurpfile m "$joint_dir/sheets_manifest.json" \
        --slurpfile layout "$qc/missing.json" --slurpfile audits "$qc/limit.json" "$joint_dir/atlas/SHEET-EXTRACT.json" |
        jq -e '.status=="REVIEW_REQUIRED" and (.issues|length)==2'
    # Run the Drive branch with the CT dimensions emitted by the field notebook.
    input=$(dirname "$(jq -er .field.path "$joint_dir/extract.json")")
    relative=${input#"$run"/}
    jq --arg frame "$scroll/$scan" '.schema="sprezzatura-drive-field-handoff-v1" | .frame=$frame |
        .ct.shape_zyx=[14,112,112] | .grid.shape_zyx=[14,112,112]' "$input/meta.json" > "$input/drive.json"
    settings SYNTHETIC_SMOKE=false TURN_START=1 TURN_END=3 SPIRAL_DIR="$relative/spiral" \
        FIELD_HANDOFF="$relative/drive.json" HV_HANDOFF="$relative/hv.json" OFFSETS_UM=0,-2,2 JOINT_TILE_SIDE=4096
    cell extract-sheets
    work=$(< "$state.work")
    joint_dir=$work/$(cut -d' ' -f1 "$work/joint.current")
    cell "$id"
    qc=$(echo "$joint_dir"/quality.*)
    jq -e '.zero_layer_round_trip and (.pieces|length)==3' "$qc/layout.json"
    [[ -s $qc/full/turn_2.npy && -s $qc/full/field_error.png ]]
    # A known observation gap at +X must move both joins. The failed
    # support audit must remain visible even if the new boundaries are good.
    (cd "$input"
     "$scratch/build/notebooks/fixtures" joint-cut-mask
     jq --arg file "$input/weak.npy" --arg sha "$(sha256sum < weak.npy | cut -c1-64)" \
        '.mask={path:$file,sha256:$sha}' drive.json > weak.json
     jq 'del(.mask)' calibration.json > unmasked.json
     "$SPREZZATURA_BIN" calibrate-spiral --config unmasked.json --output unmasked)
    settings FIELD_HANDOFF="$relative/weak.json" SPIRAL_DIR="$relative/unmasked" CUT_MODE=auto \
        JOINT_CONTINUOUS=true JOINT_TILE_SIDE=161
    cell extract-sheets
    work=$(< "$state.work")
    joint_dir=$work/$(cut -d' ' -f1 "$work/joint.current")
    reject "$id" 'Joint quality limits exceeded'
    qc=$(echo "$joint_dir"/quality.*)
    jq -e '.status=="REVIEW_REQUIRED" and .physical_acceptance==false and .zero_layer_round_trip
        and .cut.angle_deg!=0 and .cut.score>.cut.positive_x_score and .cut.selected_eligible
        and all(.cut.positive_x_joins[]; .both_observed==0)
        and all(.joins[]; .both_observed==.joined_rows and .duplicate_crossings==0 and .gaps_inside_span==0)' "$qc/audit-summary.json"
    settings TURN_END=1
    reject "$id" 'settings or receipts changed'
    reject extract-sheets 'Check turn bounds'
    settings TURN_END=3
    jq '.frame="other/scan"' "$input/drive.json" > "$input/wrong.json"
    settings FIELD_HANDOFF="$relative/wrong.json"
    reject extract-sheets 'Wrong field handoff or scan frame'
    settings FIELD_HANDOFF="$relative/drive.json"
    echo damaged >> "$input/fibres.bin"
    reject extract-sheets 'Invalid SPZFIBR1 path or digest'
)
for book in notebooks/*/*.ipynb; do
    echo "Checking $book"
    name=${book##*/}
    state=build/notebooks/${book:10:2}-${name:1:1}
    cell params
    settings DRIVE_ROOT="$scratch/runs" SYNTHETIC_SMOKE=true
    cell bootstrap
    scroll=$(awk -F= '$1=="SCROLL_ID"{print $2}' "$state.params")
    scan=$(awk -F= '$1=="SCAN_ID"{print $2}' "$state.params")
    run=$scratch/runs/$scroll/$scan
    mapfile -t stages < <(jq -r '[.cells[]|select(.cell_type=="code")|.id][2:][]' "$book")
    ((${#stages[@]} > 0))
    for id in "${stages[@]}"; do cell "$id"; done
    work=$(< "$state.work")
    case $name in
        01_full_scroll*)
            jq -e '.support_checked==true and .physical_acceptance==false' "$work/audit-result.json"
            [[ -s $work/0001.png && -s $work/mask.png && -s $work/field.png ]]
            joint audit-and-plot
            settings MULTI_TURN=false TURN_H= Z_BAND_PLANES=72 Z_OVERLAP_PLANES=16
            volume ;;
        01_extract_and_audit*)
            jq -e '.support_checked==true and .physical_acceptance==false and .status=="NUMERICAL_CHECKS_PASSED"' "$work/audit-result.json"
            jq -e 'length==1 and .[0].status=="NUMERICAL_CHECKS_PASSED"' "$work/audit-summary.json"
            [[ -s $work/0001_level_0.png && -s $work/mask_level_0.png ]]
            settings BENCHMARK_SECONDS=0.5
            cell benchmark-stage
            bwork=$(< "$state.work")
            jq -e '.schema=="sprezzatura-benchmark-v1" and .status=="COMPLETE" and .stages.mesh.status=="OK" and .stages.slim.status=="OK"' "$bwork/report/BENCHMARK.json"
            joint audit-and-pyramid ;;
        05_build_field*)
            [[ -s $run/field/solved/field.npy && -s $run/field/solved/observed.npy ]]
            [[ -s $run/field/solved/field.png && -s $run/field/solved/mask.png ]]
            jq -e '.schema=="sprezzatura-drive-field-handoff-v1" and .physical_review=="unassessed" and (.pairs.path|length)>0 and (.winding_manifest_sha256|length)==64' "$run/field/solved/field_handoff.json"
            jq -e '.field==($run+"/field/solved/field.npy") and .mask==($run+"/field/solved/observed.npy")' --arg run "$run" "$run/field/calibration.json"
            settings SYNTHETIC_SMOKE=false
            cp "$run/winding_plan/handoff.json" "$run/winding_plan/handoff.orig.json"
            jq '.manifest_sha256=("0"*64)' "$run/winding_plan/handoff.orig.json" > "$run/winding_plan/handoff.json"
            reject verify-drive-inputs 'Winding manifest SHA-256 mismatch'
            mv "$run/winding_plan/handoff.orig.json" "$run/winding_plan/handoff.json"
            cp "$run/fibres/handoff.json" "$run/fibres/handoff.orig.json"
            jq '.pairs_sha256=("0"*64)' "$run/fibres/handoff.orig.json" > "$run/fibres/handoff.json"
            reject verify-drive-inputs 'Fibres pairs.bin SHA-256 mismatch'
            mv "$run/fibres/handoff.orig.json" "$run/fibres/handoff.json" ;;
    esac
done
