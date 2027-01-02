# shellcheck shell=bash
# Shared by the whole-scroll and Drive extraction cells. Paths start at the run workspace.
joint_smoke() (
    local source_dir
    # shellcheck disable=SC2154
    source_dir=$(mktemp -d "$work/phantom.XXXXXXXX")
    cd "$source_dir" || exit 1
    export TURN_H=${TURN_H:-1} TURN_START=1 TURN_END=3 TURN_PHASE=
    export SPIRAL_DIR=${source_dir#"$RUN_ROOT"/}/spiral HV_HANDOFF=${source_dir#"$RUN_ROOT"/}/hv.json
    # shellcheck disable=SC2154
    "$fixture" joint-scan "$TURN_H"
    json --arg dir "$PWD" --arg f "$(digest field.npy)" --arg m "$(digest observed.npy)" --arg ct "$(digest ct.npy)" '
        {origin_xyz:[0,0,0],spacing_xyz:[5,5,5]} as $g |
        {field:{path:($dir+"/field.npy"),sha256:$f},mask:{path:($dir+"/observed.npy"),sha256:$m},
         ct:{path:($dir+"/ct.npy"),sha256:$ct},grid:$g,ct_grid:$g,sheet_step:1,pitch_um:5,offsets_um:[-2,0,2]}' > meta.json
    jq --arg dir "$PWD" --arg sha "$(digest fibres.bin)" '
        {schema:"sprezzatura-fibres-handoff-v1",frame:env.frame,ct_sha256:.ct.sha256,voxel_um:5,
         fibres_path:($dir+"/fibres.bin"),fibres_sha256:$sha}' meta.json > hv.json
    jq '{field:.field.path,mask:.mask.path,origin_xyz_um:.grid.origin_xyz,spacing_xyz_um:.grid.spacing_xyz,
         geometry_sheet_step:1,sheet_step:1,h:(env.TURN_H|tonumber),phase:0.35,umbilicus:[[280,280,0],[280,280,65]]}' \
         meta.json > calibration.json
    spz calibrate-spiral --config calibration.json --output spiral
    TURN_H=
    joint_extract meta.json
)

# Cut and CT tracking options operate on an immutable atlas. Pin all
# extraction settings so a second audit can reuse the very same TIFXYZ.
joint_settings_sha() {
    # shellcheck disable=SC2154
    grep -Ev '^(CUT_MODE|TRACK_3D|TRACK_GUARD|TRACK_CT_FLOOR|TRACK_RECOVER|TRACK_RECOVER_LIMIT|TRACK_PAIR|CT_FIRST|HYBRID)=' "$state.params" | sha256sum | cut -d' ' -f1
}

joint_extract() (
    local metadata=$PWD/$1 handoff refs run fdir binary params fibre_sha extraction_sha
    rm -f "$work/joint.current"
    for flag in "$JOINT_CONTINUOUS" "$LOCAL_CALIBRATION" "$ADAPTIVE_HV"; do
        [[ $flag == true || $flag == false ]] || fail 'Invalid joint mode flag'
    done
    [[ $SHEET_LOCK == true || $SHEET_LOCK == false ]] || fail 'Invalid SHEET_LOCK'
    [[ $Z_BAND_PLANES =~ ^[0-9]+$ && $Z_OVERLAP_PLANES =~ ^[0-9]+$ ]] || fail 'Invalid joint Z settings'
    [[ $JOINT_TILE_SIDE =~ ^[0-9]+$ ]] || fail 'Invalid JOINT_TILE_SIDE'
    [[ $TURN_START =~ ^-?[0-9]+$ && $TURN_END =~ ^-?[0-9]+$ ]] ||
        fail 'Set TURN_START and TURN_END to consecutive integer bounds'
    [[ $JOINT_Z_RANGE == '' || $JOINT_Z_RANGE =~ ^[0-9]+,[0-9]+$ ]] || fail 'Use z0,z1 for JOINT_Z_RANGE'
    jq -e '
        (env.TURN_START|tonumber) as $a | (env.TURN_END|tonumber) as $b |
        $a < $b and ($a|fabs)<4503599627370496 and ($b|fabs)<4503599627370496 and
        .sheet_step>0 and .pitch_um>0 and (.offsets_um|index(0)!=null) and
        all(.field,.mask,.ct; (.path|startswith("/")) and (.sha256|test("^[0-9a-f]{64}$")))' "$metadata" >/dev/null ||
        fail 'Check turn bounds, pinned sources, pitch and the zero offset'
    handoff=$(path "$HV_HANDOFF")
    jq -e --slurpfile meta "$metadata" '
        .schema=="sprezzatura-fibres-handoff-v1" and .frame==env.frame and
        .ct_sha256==$meta[0].ct.sha256 and (.fibres_sha256|test("^[0-9a-f]{64}$")) and
        (.voxel_um as $v | all($meta[0].ct_grid.spacing_xyz[]; .==$v))' "$handoff" >/dev/null ||
        fail 'Use notebook 01.1 on the same CT, frame and voxel spacing'
    binary=$(realpath -e -- "$(jq -er .fibres_path "$handoff")")
    fibre_sha=$(jq -er .fibres_sha256 "$handoff")
    [[ $binary == "$RUN_ROOT/"* && $(head -c8 "$binary") == SPZFIBR1 &&
       $(digest "$binary") == "$fibre_sha" ]] || fail 'Invalid SPZFIBR1 path or digest'
    params=$(digest "$state.params")
    extraction_sha=$(joint_settings_sha)
    run=$(mktemp -d "$work/joint.XXXXXXXX")
    cd "$run" || exit 1
    echo "Joint output: $run"
    if [[ -n $SPIRAL_DIR ]]; then
        fdir=$(path "$SPIRAL_DIR")
        [[ -z $TURN_H && -z $TURN_PHASE ]] || fail 'Choose the saved calibration or explicit turn settings'
    else
        [[ $TURN_H == 1 || $TURN_H == -1 ]] || fail 'Set the measured TURN_H or supply SPIRAL_DIR'
        jq '{field:.field.path,origin_xyz_um:.grid.origin_xyz,spacing_xyz_um:.grid.spacing_xyz,
             geometry_sheet_step:.sheet_step,sheet_step,h:(env.TURN_H|tonumber),apply_estimates:true} +
            (if env.JOINT_CONTINUOUS!="true" then {mask:.mask.path} else {} end) +
            (if .grid.shape_zyx[0]!=null and .grid.shape_zyx[0]*.grid.spacing_xyz[2]<5000 then
               {settings:{slab_um:(([1,(.grid.shape_zyx[0]/6|floor)]|max)*.grid.spacing_xyz[2]),
                          smooth_um:350,ct_planes:6,ct_window_um:1300,fibre_r_min_um:350}}
             else {} end) +
            (if env.TURN_PHASE!="" then {phase:(env.TURN_PHASE|tonumber)}
             else {ct:.ct.path,ct_origin_xyz_um:.ct_grid.origin_xyz,ct_spacing_xyz_um:.ct_grid.spacing_xyz} end)' \
            "$metadata" > calibration.json
        spz calibrate-spiral --config calibration.json --output calibration > metrology.json
        fdir=$run/calibration
    fi
    cp "$fdir/recipe.json" spiral.json
    cp "$fdir/SPIRAL-CALIBRATION.json" SPIRAL-CALIBRATION.json
    local spiral_recipe_sha spiral_cal_sha
    spiral_recipe_sha=$(digest spiral.json)
    spiral_cal_sha=$(digest SPIRAL-CALIBRATION.json)
    jq -e --slurpfile meta "$metadata" --slurpfile r SPIRAL-CALIBRATION.json '
        $meta[0] as $m | $r[0] as $c |
        $c.schema=="winding-native-spiral-calibration-v1" and
        ($c.source_sha256.corrected_field // $c.source_sha256.field)==$m.field.sha256 and
        ($c.source_sha256.mask // $m.mask.sha256)==$m.mask.sha256 and
        ($c.source_sha256.ct // $m.ct.sha256)==$m.ct.sha256 and
        .sheet_step==$m.sheet_step and (.h==1 or .h == -1) and .h==$c.h.value and
        (.phase|type=="number" and .>=0 and .<1) and .phase==$c.phase.value and
        (.umbilicus|length>=2) and (.umbilicus|length==$c.umbilicus.points) and
        all(.umbilicus[]; length==3 and all(.[]; type=="number" and isfinite)) and
        (.umbilicus as $u | [range(1; $u|length) | $u[.][2] > $u[.-1][2]] | all)' spiral.json >/dev/null ||
        fail 'Missing or incompatible spiral calibration. Check the solved field, axis, h, phase and sheet step.'
    jq --slurpfile axis spiral.json --arg bin "$binary" --arg sha "$fibre_sha" '
        {schema:"sprezzatura-sheet-extract-v1",frame:env.frame,
         field:(.field|{path,sha256}),mask:(.mask|{path,sha256}),ct:(.ct|{path,sha256}),
         grid,ct_grid,sheet_step,pitch_um,offsets_um,
         level:(env.TURN_START|tonumber),turn_end:(env.TURN_END|tonumber),multi_turn:true,joint_checks:true,
         joint_tile_side:(env.JOINT_TILE_SIDE|tonumber),jump_guard_turns:0.5,
         turn:($axis[0]|del(.sheet_step)),fibres:{path:$bin,sha256:$sha},fibre_family:"HV",
         require_mask:(env.JOINT_CONTINUOUS!="true"),local_calibration:(env.LOCAL_CALIBRATION=="true"),
         fibre_align:{solver:"auto",iterations:1200,rtol:1e-8,align_weight:(env.HV_WEIGHT|tonumber),
                      adaptive_hv:(env.ADAPTIVE_HV=="true"),border_weight:(env.BORDER_WEIGHT|tonumber),
                      umbilicus:$axis[0].umbilicus},
         sheet_lock:(if env.SHEET_LOCK=="true" then
             {enabled:true,max_shift_sheets:(if env.JOINT_CONTINUOUS=="true" then 0.005 else 0.02 end),mesh_max_stretch:1.10,pixel_max_stretch:1.10}
             else false end)}
        + (if env.JOINT_CONTINUOUS=="true" then
            {guide_smooth_sigma:(env.GUIDE_SIGMA|tonumber),min_component_fraction:0.01} else {} end)
        + (if env.JOINT_Z_RANGE!="" then {z_range:(env.JOINT_Z_RANGE|split(",")|map(tonumber))} else {} end)
        + (if (env.Z_BAND_PLANES|tonumber)>0 then
            {z_band_planes:(env.Z_BAND_PLANES|tonumber),z_overlap_planes:(env.Z_OVERLAP_PLANES|tonumber)} else {} end)
        + (if (env.WF_SURFACE_CUDA_LIBRARY // "")!="" then
            {surface_cuda:env.WF_SURFACE_CUDA_LIBRARY,surface_precision:env.SURFACE_PRECISION} else {} end)
        + (if (env.WF_SLIM_LIBRARY // "")!="" and env.ADAPTIVE_HV=="false" and (env.BORDER_WEIGHT|tonumber)==0 then {cudss:env.WF_SLIM_LIBRARY} else {} end)' "$metadata" > extract.json
    spz extract-sheet --config extract.json --output atlas
    refs=atlas/SHEET-EXTRACT.json
    jq -e --arg sha "$(digest extract.json)" '
        .status=="COMPLETE" and .config_sha256==$sha and .joint_checks.uv_checked_per_band==true and
        .physical_acceptance==false' "$refs" >/dev/null || fail 'Missing joint extraction checks'
    jq --slurpfile receipt "$refs" --arg sha "$(digest "$refs")" --arg params "$params" --arg extraction "$extraction_sha" \
       --arg srec "$spiral_recipe_sha" --arg scal "$spiral_cal_sha" '
        $receipt[0] as $r | . + {schema:"sprezzatura-joint-atlas-v1",params_sha256:$params,extraction_params_sha256:$extraction,
         receipt_sha256:$sha,spiral_recipe_sha256:$srec,spiral_calibration_sha256:$scal,
         grid_shape:$r.grid_shape,covered_pixels:$r.covered_pixels,physical_acceptance:false,
         sheets:(if $r.tiles then [$r.tiles[] | {tag:.name,tifxyz:("atlas/tiles/"+.name+"/tifxyz"),sha256,row_range,col_range}]
             else [{tag:"full",tifxyz:"atlas/tifxyz",sha256:$r.tifxyz_sha256,row_range:[0,$r.grid_shape[0]],col_range:[0,$r.grid_shape[1]]}] end)}' \
        extract.json > sheets_manifest.json
    [[ $(joint_settings_sha) == "$extraction_sha" ]] || fail 'Settings changed during joint extraction'
    printf '%s %s\n' "${run##*/}" "$(digest sheets_manifest.json)" > "$work/joint.current"
    jq '{level,turn_end,pitch_um,grid_shape,covered_pixels,tiles:(.sheets|length)}' sheets_manifest.json
)

joint_audit() (
    local dir pin qc tag path_tif out zero sha
    read -r dir pin < joint.current
    [[ $dir =~ ^joint[.][A-Za-z0-9]{8}$ ]] || fail 'Run joint extraction first'
    cd "$dir" || exit 1
    [[ $(digest sheets_manifest.json) == "$pin" &&
       $(joint_settings_sha) == "$(jq -er .extraction_params_sha256 sheets_manifest.json)" &&
       $(digest spiral.json) == "$(jq -er .spiral_recipe_sha256 sheets_manifest.json)" &&
       $(digest SPIRAL-CALIBRATION.json) == "$(jq -er .spiral_calibration_sha256 sheets_manifest.json)" &&
       $(digest atlas/SHEET-EXTRACT.json) == "$(jq -er .receipt_sha256 sheets_manifest.json)" ]] ||
        fail 'Joint settings or receipts changed. Repeat extraction.'
    qc=$(mktemp -d "$PWD/quality.XXXXXXXX")
    echo "Joint audit: $qc"
    zero=$(jq -er '.offsets_um|index(0)' sheets_manifest.json)
    printf -v zero '%04d' "$zero"
    jq -er '.sheets[] | [.tag,.tifxyz,.sha256]|@tsv' sheets_manifest.json > "$qc/tiles.tsv"
    while IFS=$'\t' read -r tag path_tif sha; do
        out=$qc/$tag
        spz verify-tifxyz --source "$path_tif" | jq -e 'select(.status=="PASS")'
        jq --arg tile "$PWD/$path_tif" --arg sha "$sha" '
            {schema:"sprezzatura-surface-audit-v1",field,mask,ct,grid,sheet_step,pitch_um,
             level,turn_end,turn,diagnostic_maps:(.require_mask==false),tifxyz:{path:$tile,sha256:$sha},max_error_sheets:(env.MAX_ERROR_SHEETS|tonumber),
             max_stretch:(env.MAX_STRETCH|tonumber)}' sheets_manifest.json > "$out.json"
        spz audit-surface --config "$out.json" --output "$out" > "$out.log" 2>&1 ||
            fail "Native audit rejected $tag. Inspect $out.log"
        "$fixture" layer "$path_tif/mask.tif" "$out/coverage.png"
        "$fixture" layer "$path_tif/layers/$zero.tif" "$out/ct.png"
        if [[ ${BUILD_PYRAMID:-false} == true ]]; then
            json --arg src "$PWD/$path_tif/layers/$zero.tif" '{schema:"sprezzatura-pyramid-v1",source:$src,tile:256}' > "$out-pyramid.json"
            spz build-pyramid --config "$out-pyramid.json" --output "$out-pyramid"
        fi
    done < "$qc/tiles.tsv"
    (cd "$qc" || exit 1; "$fixture" turn-maps ../sheets_manifest.json "$zero" "$CUT_MODE" > layout.json)
    local base_limit=$TRACK_RECOVER_LIMIT
    if [[ $HYBRID == true ]]; then
        local CT_FIRST=true TRACK_3D=true TRACK_GUARD=true TRACK_RECOVER=true TRACK_PAIR=true
        base_limit=0.02
    fi
    if [[ $CT_FIRST == true ]]; then
        mkdir "$qc/material"
        (cd "$qc/material" || exit 1; "$fixture" ct-first ../../sheets_manifest.json "$TRACK_CT_FLOOR" > report.json)
        jq --slurpfile r "$qc/material/report.json" '. + {material:$r[0]}' "$qc/layout.json" > "$qc/with-material.json"
        mv "$qc/with-material.json" "$qc/layout.json"
    fi
    if [[ $TRACK_3D == true ]]; then
        local recovery=$TRACK_RECOVER pairs=$TRACK_PAIR
        if [[ $TRACK_GUARD == false ]]; then recovery=false; fi
        if [[ $recovery == false ]]; then pairs=false; fi
        (cd "$qc" || exit 1; "$fixture" track-3d ../sheets_manifest.json "$TRACK_GUARD" "$TRACK_CT_FLOOR" "$recovery" "$base_limit" "$pairs" > tracking.json)
        jq --slurpfile t "$qc/tracking.json" '. + {tracking:$t[0]}' "$qc/layout.json" > "$qc/with-track.json"
        mv "$qc/with-track.json" "$qc/layout.json"
    fi
    if [[ $HYBRID == true ]]; then
        mkdir "$qc/hybrid"
        (cd "$qc/hybrid" || exit 1; "$fixture" hybrid ../../sheets_manifest.json .. ../material "$TRACK_RECOVER_LIMIT" > report.json)
        jq --slurpfile h "$qc/hybrid/report.json" '. + {hybrid:$h[0]}' "$qc/layout.json" > "$qc/with-hybrid.json"
        mv "$qc/with-hybrid.json" "$qc/layout.json"
    fi
    jq -s '.' "$qc"/*/AUDIT.json > "$qc/tiles.json"
    # shellcheck disable=SC2154
    jq -e -f "$joint_rules" --slurpfile m sheets_manifest.json --slurpfile layout "$qc/layout.json" \
        --slurpfile audits "$qc/tiles.json" atlas/SHEET-EXTRACT.json > "$qc/audit-summary.json"
    cat "$qc/audit-summary.json"
    jq -e '.status=="NUMERICAL_CHECKS_PASSED"' "$qc/audit-summary.json" >/dev/null ||
        fail "Joint quality limits exceeded. Inspect $qc/audit-summary.json and the tile maps."
)
