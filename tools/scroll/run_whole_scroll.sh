#!/usr/bin/env bash
# Whole-scroll sub-2 TB Phase A (solve) and Phase B (extract) runner for Linux / multi-GPU hosts.
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage:
  run_whole_scroll.sh solve [options]
  run_whole_scroll.sh extract [options]

Phase A (`solve`):
  --plan <PLAN.json>            Input winding-surface-scroll-v1 PLAN.json (required unless --winding-manifest or --compact-dir)
  --winding-manifest <json>     Existing winding_tiles.json (v1 or paged-v1) to skip inference and pack/solve directly
  --compact-dir <dir>           Existing SPZOBS1 compact_obs directory to skip inference and packing
  --pairs <pairs.bin>           Optional SPZPAIR1 fibre constraints file (from sprezzatura fibres)
  --alpha-fib <float>           Fibre constraint weight when --pairs is set (default: 50.0)
  --min-pair-weight <float>     Minimum pair weight filter for --pairs (default: 0.0)
  --huber-wsm <float>           Huber threshold on WSM residuals (default: 0.0 = quadratic)
  --huber-pairs <float>         Huber threshold on fibre pair residuals (default: 0.0 = quadratic)
  --max-lag <int>               Maximum pair lag index to include from --pairs (default: 255)
  --irls-steps <int>            IRLS outer iterations when --huber-wsm or --huber-pairs > 0 (default: 1)
  --ct <path>                   CT Zarr v2 or NPY volume (required)
  --ct-voxel-um <float>         CT voxel spacing in um (required with --winding-manifest or --compact-dir)
  --ct-origin-xyz <x,y,z>       CT physical origin in um for --winding-manifest or --compact-dir (default: 0,0,0)
  --frame <name>                Optional scan frame label override (default: from plan/manifest)
  --checkpoint <path>           WSM v3 checkpoint path (required with --plan)
  --checkpoint-sha256 <hex>     Trusted SHA-256 of checkpoint (or SPREZZATURA_WINDING_SHA256)
  --out <dir>                   Output run directory (required)
  --bin-dir <dir>               Directory containing sprezzatura and sprezzatura-nn (default: build/release)
  --cuda-solver <path>          Path to sprezzatura-scroll-cuda (default: <bin-dir>/sprezzatura-scroll-cuda, build/release/sprezzatura-scroll-cuda, or legacy paris4_wsm_ridge_global_cuda)
  --devices <csv>               CUDA device ordinals, e.g. 0 or 0,1,2,3 (default: 0)
  --superband-z <int>           Field planes per super-band for <2 TB peak disk (default: 0 = monolithic)
  --superband-halo <int>        Z overlap/halo in field planes between super-bands (default: 64)
  --overlap-pack <0|1>          Overlap CPU SPZOBS1 packing of super-band k with GPU inference of k+1 (default: 1; holds up to 2 super-bands of raw .npz + concurrent pack RAM; use 0 if disk/RAM is tight)
  --delete-raw-npz              Delete raw .npz tiles after each SPZOBS1 pack step
  --prob-peaks <0|1>            Enable unbiased 1D peak-density pitch scaling during pack (default: 1)
  --inpaint-passes <int>        Harmonic inpaint passes (default: 32)
  --schwarz-sweeps <int>        Red-Black Schwarz sweeps (default: 1)
  --coarse-ds <int>             Coarse downsample factor (default: 0 = auto)
  --out-dtype <fp32|fp64>       Stitched field dtype (default: fp32)
  --rtol <float>                Solver relative residual tolerance (default: 1e-6 for fp32, 1e-8 for fp64)
  --vram-util <float>           Target fraction of free VRAM per GPU for band sizing (default: 0.78)
  --precision <bf16|fp32>       WSM inference precision (default: bf16)
  --layout <first|last>         WSM tensor layout (default: first; fastest on RTX 4090 cuDNN 9.1)
  --algorithms <heuristic|shared> cuDNN algorithm mode (default: heuristic)
  --grad-fp32 <0|1>             Store WSM grad_phi_xyz in float32 (default: 1)
  --batch <int>                 WSM inference batch size (default: 2)
  --readers <int>               WSM reader threads (default: 8)
  --writers <int>               WSM writer threads (default: 4)
  --resume                      Skip super-bands already covered by compact_manifest.json

Phase B (`extract`):
  --run <dir>                   Output directory produced by Phase A (`PHASE_A_RECEIPT.json`) (required)
  --levels <csv|auto:N>         Comma-separated target levels (e.g. -100,-99,-98) or auto:N across [p05,p95] (required)
  --bin-dir <dir>               Directory containing sprezzatura (default: from PHASE_A_RECEIPT.json or build/release)
  --z-band-planes <int>         Overlapping Z-band extraction height in field planes (default: 72; 0 = monolithic)
  --z-overlap-planes <int>      Overlap between Z extraction bands (default: 16)
  --sheet-lock <0|1>            Enable bounded CT sheet locking (default: 1)
  --pitch-um <float>            Output raster pitch in um (default: CT voxel spacing)
  --offsets-um <csv>            Normal sampling offsets in um (default: -pitch,0,+pitch)
  --sheet-step <float>          Raw field units per turn (default: 1.0)
  --audit                       Run verify-tifxyz and audit-surface on every extracted sheet/tile
  --max-error-sheets <float>    Surface audit projection tolerance (default: 0.05)
  --max-stretch <float>         Surface audit stretch tolerance (default: 2.0)
USAGE
}

fail() { echo "ERROR: $*" >&2; exit 1; }
need_arg() { (($1 >= 2)) || fail "missing value for $2"; }
digest() { sha256sum < "$1" | cut -d' ' -f1; }

resolve_bins() {
    local bin_dir=$1 cuda_solver_in=$2
    SPZ_BIN=$(realpath -e "$bin_dir/sprezzatura") || fail "missing sprezzatura in $bin_dir"
    NN_BIN="$bin_dir/sprezzatura-nn"
    FIXTURES_BIN="$bin_dir/fixtures"
    if [[ ! -x $FIXTURES_BIN && -x build/notebooks/fixtures ]]; then
        FIXTURES_BIN=$(realpath -e build/notebooks/fixtures)
    fi
    if [[ -n $cuda_solver_in ]]; then
        CUDA_SOLVER=$(realpath -e "$cuda_solver_in") || fail "missing --cuda-solver: $cuda_solver_in"
    elif [[ -x $bin_dir/sprezzatura-scroll-cuda ]]; then
        CUDA_SOLVER=$(realpath -e "$bin_dir/sprezzatura-scroll-cuda")
    elif [[ -x build/release/sprezzatura-scroll-cuda ]]; then
        CUDA_SOLVER=$(realpath -e build/release/sprezzatura-scroll-cuda)
    elif [[ -x $bin_dir/paris4_wsm_ridge_global_cuda ]]; then
        CUDA_SOLVER=$(realpath -e "$bin_dir/paris4_wsm_ridge_global_cuda")
    elif [[ -x build/benchmarks/paris4_wsm_ridge_global_cuda ]]; then
        CUDA_SOLVER=$(realpath -e build/benchmarks/paris4_wsm_ridge_global_cuda)
    else
        CUDA_SOLVER=""
    fi
    local lib
    for lib in solver ct cuda qual geometry cudss; do
        if [[ -f $bin_dir/libwf_$lib.so ]]; then
            local key=${lib^^}
            [[ $key != CUDSS ]] || key=SLIM
            export "WF_${key}_LIBRARY=$(realpath -e "$bin_dir/libwf_$lib.so")"
        fi
    done
}

cmd_solve() {
    local plan="" manifest="" compact_in="" ct="" ct_voxel_opt="" ct_origin_opt="0,0,0" frame_opt=""
    local pairs_in="" alpha_fib="" min_pair_w="0.0" huber_wsm="0.0" huber_pairs="0.0" max_lag="255" irls_steps="1"
    local ckpt="" ckpt_sha="${SPREZZATURA_WINDING_SHA256:-}"
    local out="" bin_dir="build/release" cuda_solver_in="" devices="0"
    local superband_z=0 superband_halo=64 overlap_pack=1 delete_raw=0 prob_peaks=1
    local inpaint_passes=32 schwarz_sweeps=1 coarse_ds=0 out_dtype="fp32" rtol="" vram_util="0.78"
    local precision="bf16" layout="first" algorithms="heuristic" grad_fp32=1
    local batch=2 readers=8 writers=4 resume=0

    while (($# > 0)); do
        case $1 in
            --plan) need_arg $# "$1"; plan=$2; shift 2 ;;
            --winding-manifest) need_arg $# "$1"; manifest=$2; shift 2 ;;
            --compact-dir) need_arg $# "$1"; compact_in=$2; shift 2 ;;
            --pairs) need_arg $# "$1"; pairs_in=$2; shift 2 ;;
            --alpha-fib) need_arg $# "$1"; alpha_fib=$2; shift 2 ;;
            --min-pair-weight) need_arg $# "$1"; min_pair_w=$2; shift 2 ;;
            --huber-wsm) need_arg $# "$1"; huber_wsm=$2; shift 2 ;;
            --huber-pairs) need_arg $# "$1"; huber_pairs=$2; shift 2 ;;
            --max-lag) need_arg $# "$1"; max_lag=$2; shift 2 ;;
            --irls-steps) need_arg $# "$1"; irls_steps=$2; shift 2 ;;
            --ct) need_arg $# "$1"; ct=$2; shift 2 ;;
            --ct-voxel-um) need_arg $# "$1"; ct_voxel_opt=$2; shift 2 ;;
            --ct-origin-xyz) need_arg $# "$1"; ct_origin_opt=$2; shift 2 ;;
            --frame) need_arg $# "$1"; frame_opt=$2; shift 2 ;;
            --checkpoint) need_arg $# "$1"; ckpt=$2; shift 2 ;;
            --checkpoint-sha256) need_arg $# "$1"; ckpt_sha=$2; shift 2 ;;
            --out) need_arg $# "$1"; out=$2; shift 2 ;;
            --bin-dir) need_arg $# "$1"; bin_dir=$2; shift 2 ;;
            --cuda-solver) need_arg $# "$1"; cuda_solver_in=$2; shift 2 ;;
            --devices) need_arg $# "$1"; devices=$2; shift 2 ;;
            --superband-z) need_arg $# "$1"; superband_z=$2; shift 2 ;;
            --superband-halo) need_arg $# "$1"; superband_halo=$2; shift 2 ;;
            --overlap-pack) need_arg $# "$1"; overlap_pack=$2; shift 2 ;;
            --delete-raw-npz) delete_raw=1; shift ;;
            --prob-peaks) need_arg $# "$1"; prob_peaks=$2; shift 2 ;;
            --inpaint-passes) need_arg $# "$1"; inpaint_passes=$2; shift 2 ;;
            --schwarz-sweeps) need_arg $# "$1"; schwarz_sweeps=$2; shift 2 ;;
            --coarse-ds) need_arg $# "$1"; coarse_ds=$2; shift 2 ;;
            --out-dtype) need_arg $# "$1"; out_dtype=$2; shift 2 ;;
            --rtol) need_arg $# "$1"; rtol=$2; shift 2 ;;
            --vram-util) need_arg $# "$1"; vram_util=$2; shift 2 ;;
            --precision) need_arg $# "$1"; precision=$2; shift 2 ;;
            --layout) need_arg $# "$1"; layout=$2; shift 2 ;;
            --algorithms) need_arg $# "$1"; algorithms=$2; shift 2 ;;
            --grad-fp32) need_arg $# "$1"; grad_fp32=$2; shift 2 ;;
            --batch) need_arg $# "$1"; batch=$2; shift 2 ;;
            --readers) need_arg $# "$1"; readers=$2; shift 2 ;;
            --writers) need_arg $# "$1"; writers=$2; shift 2 ;;
            --resume) resume=1; shift ;;
            -h|--help) usage; exit 0 ;;
            *) fail "unknown solve option: $1" ;;
        esac
    done

    [[ -n $out ]] || fail "--out is required"
    [[ -n $ct ]] || fail "--ct is required"
    local src_count=0
    [[ -n $plan ]] && src_count=$((src_count + 1))
    [[ -n $manifest ]] && src_count=$((src_count + 1))
    [[ -n $compact_in ]] && src_count=$((src_count + 1))
    ((src_count == 1)) || fail "provide exactly one of --plan, --winding-manifest, or --compact-dir"
    if [[ -n $pairs_in ]]; then
        pairs_in=$(realpath -e "$pairs_in") || fail "missing --pairs: $pairs_in"
        [[ -n $alpha_fib ]] || alpha_fib="50.0"
    else
        [[ -n $alpha_fib ]] || alpha_fib="0.0"
    fi
    alpha_fib=$(jq -ner --arg v "$alpha_fib" '($v | tonumber) | select(isfinite and . >= 0)') || fail "invalid --alpha-fib: $alpha_fib"
    min_pair_w=$(jq -ner --arg v "$min_pair_w" '($v | tonumber) | select(isfinite and . >= 0)') || fail "invalid --min-pair-weight: $min_pair_w"
    huber_wsm=$(jq -ner --arg v "$huber_wsm" '($v | tonumber) | select(isfinite and . >= 0)') || fail "invalid --huber-wsm: $huber_wsm"
    huber_pairs=$(jq -ner --arg v "$huber_pairs" '($v | tonumber) | select(isfinite and . >= 0)') || fail "invalid --huber-pairs: $huber_pairs"
    max_lag=$(jq -ner --arg v "$max_lag" '($v | tonumber) | select(isfinite and . >= 0 and . <= 255 and (. == floor)) | floor') || fail "invalid --max-lag: $max_lag"
    irls_steps=$(jq -ner --arg v "$irls_steps" '($v | tonumber) | select(isfinite and . >= 1 and (. == floor)) | floor') || fail "invalid --irls-steps: $irls_steps"
    [[ $devices =~ ^[0-9]+(,[0-9]+)*$ ]] || fail "invalid --devices (expected comma-separated GPU ordinals like 0,1): $devices"
    [[ $out_dtype == fp32 || $out_dtype == fp64 ]] || fail "invalid --out-dtype: $out_dtype"
    if [[ -z $rtol ]]; then
        if [[ $out_dtype == fp32 ]]; then rtol="1e-6"; else rtol="1e-8"; fi
    fi
    rtol=$(jq -ner --arg v "$rtol" '($v | tonumber) | select(isfinite and . > 0 and . < 1)') || fail "invalid --rtol: $rtol"
    vram_util=$(jq -ner --arg v "$vram_util" '($v | tonumber) | select(isfinite and . > 0.1 and . <= 0.95)') || fail "invalid --vram-util: $vram_util"
    [[ $layout == first || $layout == last ]] || fail "invalid --layout: $layout"
    [[ $precision == bf16 || $precision == fp32 ]] || fail "invalid --precision: $precision"
    [[ $algorithms == heuristic || $algorithms == shared ]] || fail "invalid --algorithms: $algorithms"
    [[ $superband_z =~ ^[0-9]+$ ]] || fail "invalid --superband-z"
    [[ $superband_halo =~ ^[0-9]+$ ]] || fail "invalid --superband-halo"
    [[ $overlap_pack == 0 || $overlap_pack == 1 ]] || fail "invalid --overlap-pack: $overlap_pack"
    [[ $prob_peaks == 0 || $prob_peaks == 1 ]] || fail "invalid --prob-peaks: $prob_peaks"
    [[ $grad_fp32 == 0 || $grad_fp32 == 1 ]] || fail "invalid --grad-fp32: $grad_fp32"

    resolve_bins "$bin_dir" "$cuda_solver_in"
    [[ -n $CUDA_SOLVER && -x $CUDA_SOLVER ]] || fail "missing sprezzatura-scroll-cuda (or legacy paris4_wsm_ridge_global_cuda)"
    ct=$(realpath -e "$ct") || fail "missing CT: $ct"
    mkdir -p "$out"
    out=$(realpath -e "$out")

    local ct_sha ct_shape
    ct_sha=$("$SPZ_BIN" hash --source "$ct" | jq -er .sha256)
    ct_shape=$("$SPZ_BIN" inspect --source "$ct" | jq -ec .shape)

    local compact_dir="$out/compact_obs"
    if [[ -n $compact_in ]]; then
        compact_dir=$(realpath -e "$compact_in") || fail "missing --compact-dir: $compact_in"
    else
        mkdir -p "$compact_dir"
    fi
    local schwarz_dir="$out/schwarz_${out_dtype}"
    local field_path="$schwarz_dir/field.npy"
    local mask_path="$schwarz_dir/observed.npy"
    mkdir -p "$schwarz_dir"

    local infer_devices
    infer_devices=$(jq -nr --arg d "$devices" '$d | split(",") | map("cuda:" + .) | join(",")')

    local ct_voxel_um="" ct_origin_xyz="" frame=""
    if [[ -n $plan ]]; then
        plan=$(realpath -e "$plan") || fail "missing --plan: $plan"
        [[ -n $ckpt ]] || fail "--checkpoint is required with --plan"
        ckpt=$(realpath -e "$ckpt") || fail "missing --checkpoint: $ckpt"
        [[ -n $ckpt_sha ]] || fail "--checkpoint-sha256 (or SPREZZATURA_WINDING_SHA256) is required"
        [[ -x $NN_BIN ]] || fail "missing sprezzatura-nn in $bin_dir"

        local schema
        schema=$(jq -er '.schema' "$plan")
        [[ $schema == "winding-surface-scroll-v1" ]] || fail "expected winding-surface-scroll-v1 plan, got $schema"

        # Compute exact global field lattice from PLAN.json matching winding_stream.cpp.
        local meta
        meta=$(jq -c '
            .ratio as $r | .voxel_spacing_um as $v | .origin_xyz as $o |
            (.windows | map(.lo_zyx[0]) | min) as $mz |
            (.windows | map(.lo_zyx[1]) | min) as $my |
            (.windows | map(.lo_zyx[2]) | min) as $mx |
            (.windows | map(((.lo_zyx[0] - $mz) / $r | floor) + (((.shape_zyx[0] + $r - 1) / $r) | floor)) | max) as $nz |
            (.windows | map(((.lo_zyx[1] - $my) / $r | floor) + (((.shape_zyx[1] + $r - 1) / $r) | floor)) | max) as $ny |
            (.windows | map(((.lo_zyx[2] - $mx) / $r | floor) + (((.shape_zyx[2] + $r - 1) / $r) | floor)) | max) as $nx |
            {ratio:$r, voxel_um:$v, field_sp:($v*$r), frame:.frame,
             ct_origin_xyz:$o,
             min_lo_zyx:[$mz,$my,$mx],
             full_zyx:[$nz,$ny,$nx],
             grid_origin_xyz:[($o[0]+$mx*$v), ($o[1]+$my*$v), ($o[2]+$mz*$v)]}
        ' "$plan")
        local ratio field_sp full_nz full_ny full_nx g_ox g_oy g_oz min_lo_z
        ratio=$(jq -er '.ratio' <<< "$meta")
        ct_voxel_um=$(jq -er '.voxel_um' <<< "$meta")
        field_sp=$(jq -er '.field_sp' <<< "$meta")
        frame=$(jq -er '.frame' <<< "$meta")
        ct_origin_xyz=$(jq -ec '.ct_origin_xyz' <<< "$meta")
        full_nz=$(jq -er '.full_zyx[0]' <<< "$meta")
        full_ny=$(jq -er '.full_zyx[1]' <<< "$meta")
        full_nx=$(jq -er '.full_zyx[2]' <<< "$meta")
        g_ox=$(jq -er '.grid_origin_xyz[0]' <<< "$meta")
        g_oy=$(jq -er '.grid_origin_xyz[1]' <<< "$meta")
        g_oz=$(jq -er '.grid_origin_xyz[2]' <<< "$meta")
        min_lo_z=$(jq -er '.min_lo_zyx[0]' <<< "$meta")

        local pack_common=(--confidence-weights 1 --unobserved-weight 1e-4)
        if ((prob_peaks == 1)); then pack_common+=(--prob-peaks); fi

        if ((superband_z == 0 || superband_z >= full_nz)); then
            local inf_root="$out/inference"
            local ws_dir="$inf_root/winding-surface"
            mkdir -p "$ws_dir"
            cp -f "$plan" "$ws_dir/PLAN.json"
            jq -n --arg ct "$ct" --argjson b "$batch" --argjson r "$readers" --argjson w "$writers" \
                '{schema:"sprezzatura-winding-v1",ct:$ct,batch:$b,readers:$r,writers:$w,engine:"eager",robust_sync:true,fast_fsync:true,sparse_air:true}' \
                > "$out/winding.json"
            echo "[phase-a] monolithic WSM inference on $infer_devices (grid=${full_nz}x${full_ny}x${full_nx} sp=${field_sp}um)"
            SPREZZATURA_NN_CHECKPOINT_SHA256="$ckpt_sha" \
                SPREZZATURA_NN_PRECISION="$precision" \
                SPREZZATURA_NN_LAYOUT="$layout" \
                SPREZZATURA_NN_GRAD_FP32="$grad_fp32" \
                SPREZZATURA_NN_ALGORITHMS="$algorithms" \
                "$SPZ_BIN" winding --config "$out/winding.json" --provider "$NN_BIN" \
                --checkpoint "$ckpt" --device "$infer_devices" --output "$inf_root" |
                jq -e 'select(.status=="READY")'
            "$CUDA_SOLVER" --from-winding "$ws_dir/winding_tiles.json" 0 "$full_nz" \
                --pack-compact "$compact_dir" "${pack_common[@]}"
            if ((delete_raw == 1)); then
                rm -rf "$ws_dir/tiles"
            fi
        else
            # Incremental overlapping Z super-bands with automatic +/-1 sign alignment (<2 TB peak disk).
            local min_halo
            min_halo=$(jq -nr --argjson sp "$field_sp" --argjson pp "$prob_peaks" \
                'if $pp == 1 then (((500.0 / $sp) | ceil) + 32) else 32 end')
            if ((superband_halo < min_halo)); then
                echo "[phase-a] raising --superband-halo from $superband_halo to $min_halo (500um prob_peaks halo + 32-plane sign overlap)"
                superband_halo=$min_halo
            fi
            local emit0=0 sb_idx=0 pack_pid="" resume_cov_end=0
            if ((resume == 1)) && [[ -f $compact_dir/compact_manifest.json ]]; then
                resume_cov_end=$(jq -r '(.slabs | map(.z1) | max) // 0' "$compact_dir/compact_manifest.json")
            fi
            cleanup_pack_bg() {
                if [[ -n ${pack_pid:-} ]]; then
                    kill "$pack_pid" 2>/dev/null || true
                    wait "$pack_pid" 2>/dev/null || true
                    pack_pid=""
                fi
            }
            trap cleanup_pack_bg EXIT
            trap 'cleanup_pack_bg; exit 143' TERM
            trap 'cleanup_pack_bg; exit 130' INT
            wait_pack_bg() {
                if [[ -n $pack_pid ]]; then
                    local rc=0
                    wait "$pack_pid" || rc=$?
                    pack_pid=""
                    ((rc == 0)) || fail "background --pack-compact failed (exit=$rc)"
                fi
            }
            while ((emit0 < full_nz)); do
                local emit1=$((emit0 + superband_z))
                if ((emit1 > full_nz)); then emit1=$full_nz; fi
                # Merge tiny trailing sliver (< 64 planes) into the current super-band.
                if ((emit1 < full_nz && (full_nz - emit1) < 64)); then emit1=$full_nz; fi

                if ((resume == 1 && resume_cov_end >= emit1)); then
                    echo "[phase-a] resume: skipping super-band $sb_idx global z=[$emit0,$emit1) (already covered to $resume_cov_end)"
                    emit0=$emit1
                    sb_idx=$((sb_idx + 1))
                    continue
                fi

                local want0=$((emit0 > superband_halo ? emit0 - superband_halo : 0))
                local want1=$((emit1 + superband_halo < full_nz ? emit1 + superband_halo : full_nz))
                local sb_root="$out/superbands/sb_${sb_idx}"
                local sb_ws="$sb_root/winding-surface"
                mkdir -p "$sb_ws"

                jq --argjson r "$ratio" --argjson mz "$min_lo_z" --argjson w0 "$want0" --argjson w1 "$want1" '
                    .windows |= map(
                        (((.lo_zyx[0] - $mz) / $r) | floor) as $fz0 |
                        ($fz0 + (((.shape_zyx[0] + $r - 1) / $r) | floor)) as $fz1 |
                        select($fz1 > $w0 and $fz0 < $w1)
                    )' "$plan" > "$sb_ws/PLAN.json"
                local n_win
                n_win=$(jq '.windows | length' "$sb_ws/PLAN.json")
                ((n_win > 0)) || fail "super-band $sb_idx produced zero windows for z=[$want0,$want1)"

                jq -n --arg ct "$ct" --argjson b "$batch" --argjson r "$readers" --argjson w "$writers" \
                    '{schema:"sprezzatura-winding-v1",ct:$ct,batch:$b,readers:$r,writers:$w,engine:"eager",robust_sync:true,fast_fsync:true,sparse_air:true}' \
                    > "$sb_root/winding.json"
                echo "[phase-a] super-band $sb_idx: global emit=[$emit0,$emit1) halo=[$want0,$want1) windows=$n_win"
                SPREZZATURA_NN_CHECKPOINT_SHA256="$ckpt_sha" \
                    SPREZZATURA_NN_PRECISION="$precision" \
                    SPREZZATURA_NN_LAYOUT="$layout" \
                    SPREZZATURA_NN_GRAD_FP32="$grad_fp32" \
                    SPREZZATURA_NN_ALGORITHMS="$algorithms" \
                    "$SPZ_BIN" winding --config "$sb_root/winding.json" --provider "$NN_BIN" \
                    --checkpoint "$ckpt" --device "$infer_devices" --output "$sb_root" |
                    jq -e 'select(.status=="READY")'

                local sb_manifest="$sb_ws/winding_tiles.json"
                # Compute sb_dz directly from sb PLAN.json so winding-tiles-paged-v1 manifests work identically.
                local sb_dz
                sb_dz=$(jq -er --argjson r "$ratio" --argjson mz "$min_lo_z" \
                    '(((.windows | map(.lo_zyx[0]) | min) - $mz) / $r) | floor' "$sb_ws/PLAN.json")
                local req_gz0=$emit0
                if ((sb_idx > 0)); then
                    local ov_start=$((emit0 > 32 ? emit0 - 32 : 0))
                    if ((ov_start < sb_dz)); then ov_start=$sb_dz; fi
                    req_gz0=$ov_start
                fi
                local loc_z0=$((req_gz0 - sb_dz))
                local loc_z1=$((emit1 - sb_dz))
                ((loc_z0 >= 0 && loc_z1 >= loc_z0 + 2)) || fail "invalid local pack range [$loc_z0,$loc_z1) for sb_$sb_idx"

                # Wait for previous super-band pack before launching this pack so --align-sign and manifest updates stay strictly sequential.
                wait_pack_bg
                if ((overlap_pack == 1 && emit1 < full_nz)); then
                    (
                        set -euo pipefail
                        child_pid=""
                        stop_child() {
                            if [[ -n $child_pid ]]; then
                                kill "$child_pid" 2>/dev/null || true
                                wait "$child_pid" 2>/dev/null || true
                                child_pid=""
                            fi
                        }
                        trap 'stop_child; exit 143' TERM
                        trap 'stop_child; exit 130' INT
                        "$CUDA_SOLVER" --from-winding "$sb_manifest" "$loc_z0" "$loc_z1" \
                            --pack-compact "$compact_dir" \
                            --compact-grid "$full_nz" "$full_ny" "$full_nx" "$g_ox" "$g_oy" "$g_oz" \
                            --align-sign "${pack_common[@]}" &
                        child_pid=$!
                        wait "$child_pid"
                        child_pid=""
                        if ((delete_raw == 1)); then
                            rm -rf "$sb_ws/tiles"
                        fi
                    ) &
                    pack_pid=$!
                else
                    "$CUDA_SOLVER" --from-winding "$sb_manifest" "$loc_z0" "$loc_z1" \
                        --pack-compact "$compact_dir" \
                        --compact-grid "$full_nz" "$full_ny" "$full_nx" "$g_ox" "$g_oy" "$g_oz" \
                        --align-sign "${pack_common[@]}"
                    if ((delete_raw == 1)); then
                        rm -rf "$sb_ws/tiles"
                    fi
                fi
                emit0=$emit1
                sb_idx=$((sb_idx + 1))
            done
            wait_pack_bg
            trap - EXIT TERM INT
        fi
    elif [[ -n $compact_in ]]; then
        [[ -n $ct_voxel_opt ]] || fail "--ct-voxel-um is required with --compact-dir"
        ct_voxel_um=$(jq -ner --arg v "$ct_voxel_opt" '($v | tonumber) | select(isfinite and . > 0)') ||
            fail "invalid --ct-voxel-um: $ct_voxel_opt"
        ct_origin_xyz=$(jq -nec --arg o "$ct_origin_opt" \
            '$o | split(",") | map(gsub("^ +| +$";"") | tonumber) | select(length == 3 and all(.[]; isfinite))') ||
            fail "invalid --ct-origin-xyz (expected x,y,z): $ct_origin_opt"
        frame=${frame_opt:-compact}
    else
        manifest=$(realpath -e "$manifest") || fail "missing --winding-manifest: $manifest"
        [[ -n $ct_voxel_opt ]] || fail "--ct-voxel-um is required with --winding-manifest"
        ct_voxel_um=$(jq -ner --arg v "$ct_voxel_opt" '($v | tonumber) | select(isfinite and . > 0)') ||
            fail "invalid --ct-voxel-um: $ct_voxel_opt"
        ct_origin_xyz=$(jq -nec --arg o "$ct_origin_opt" \
            '$o | split(",") | map(gsub("^ +| +$";"") | tonumber) | select(length == 3 and all(.[]; isfinite))') ||
            fail "invalid --ct-origin-xyz (expected x,y,z): $ct_origin_opt"
        local m_schema m_sp m_nz
        m_schema=$(jq -er '.schema' "$manifest")
        m_sp=$(jq -er '.voxel_um' "$manifest")
        frame=$(jq -er '.frame // "imported"' "$manifest")
        if [[ $m_schema == "winding-tiles-v1" ]]; then
            m_nz=$(jq -er --argjson sp "$m_sp" '
                (.tiles | map(.origin_xyz[2]) | min) as $oz |
                (.tiles | map((((.origin_xyz[2] - $oz) / $sp) | round) + .shape_zyx[0]) | max)
            ' "$manifest")
        elif [[ $m_schema == "winding-tiles-paged-v1" ]]; then
            local mdir npages pi pfiles=()
            mdir=$(dirname "$manifest")
            npages=$(jq -er '.pages | length' "$manifest")
            ((npages > 0)) || fail "empty paged winding manifest: $manifest"
            for ((pi = 0; pi < npages; ++pi)); do
                local pf="$mdir/signed-tiles-${pi}.json"
                [[ -f $pf ]] || fail "missing signed tile page: $pf"
                pfiles+=("$pf")
            done
            m_nz=$(jq -ser --argjson sp "$m_sp" '
                [.[][] | .[0]] as $tiles |
                ($tiles | map(.origin_xyz[2]) | min) as $oz |
                ($tiles | map((((.origin_xyz[2] - $oz) / $sp) | round) + .shape_zyx[0]) | max)
            ' "${pfiles[@]}")
        else
            fail "unsupported winding manifest schema: $m_schema"
        fi
        local pack_common=(--confidence-weights 1 --unobserved-weight 1e-4)
        if ((prob_peaks == 1)); then pack_common+=(--prob-peaks); fi
        "$CUDA_SOLVER" --from-winding "$manifest" 0 "$m_nz" --pack-compact "$compact_dir" "${pack_common[@]}"
    fi

    local cm_path="$compact_dir/compact_manifest.json"
    [[ -f $cm_path ]] || fail "missing compact_manifest.json after packing"
    local cm_nz cm_ny cm_nx cm_sp cm_ox cm_oy cm_oz
    cm_nz=$(jq -er '.full_nz' "$cm_path")
    cm_ny=$(jq -er '.full_ny' "$cm_path")
    cm_nx=$(jq -er '.full_nx' "$cm_path")
    cm_sp=$(jq -er '.sp' "$cm_path")
    cm_ox=$(jq -er '.ox' "$cm_path")
    cm_oy=$(jq -er '.oy' "$cm_path")
    cm_oz=$(jq -er '.oz' "$cm_path")

    if [[ -n $frame_opt ]]; then frame=$frame_opt; fi
    local ct_ox ct_oy ct_oz
    ct_ox=$(jq -ner --argjson o "$ct_origin_xyz" '$o[0]')
    ct_oy=$(jq -ner --argjson o "$ct_origin_xyz" '$o[1]')
    ct_oz=$(jq -ner --argjson o "$ct_origin_xyz" '$o[2]')

    echo "[phase-a] multi-GPU 2-Level Schwarz solve on devices=$devices grid=${cm_nz}x${cm_ny}x${cm_nx} dtype=$out_dtype rtol=$rtol vram_util=$vram_util"
    local schwarz_extra=()
    local pairs_sha=""
    local need_pos
    need_pos=$(jq -nr --argjson h "$huber_wsm" --argjson hp "$huber_pairs" --argjson s "$irls_steps" '($h > 0) or ($hp > 0) or ($s > 1)')
    if [[ -n $pairs_in ]]; then
        pairs_sha=$(digest "$pairs_in")
        schwarz_extra=(--pairs-file "$pairs_in" --src-sp "$ct_voxel_um" --src-origin "$ct_ox" "$ct_oy" "$ct_oz" "$alpha_fib" "$min_pair_w" "$huber_wsm" "$irls_steps" "$inpaint_passes" "$max_lag" "$huber_pairs")
    elif [[ $need_pos == true ]]; then
        schwarz_extra=(--pairs-file none --src-sp "$ct_voxel_um" --src-origin "$ct_ox" "$ct_oy" "$ct_oz" "0.0" "$min_pair_w" "$huber_wsm" "$irls_steps" "$inpaint_passes" "$max_lag" "$huber_pairs")
    fi
    "$CUDA_SOLVER" --from-compact "$compact_dir" 0 "$cm_nz" \
        --schwarz-bands "$schwarz_dir" \
        --devices "$devices" \
        --schwarz-sweeps "$schwarz_sweeps" \
        --coarse-ds "$coarse_ds" \
        --coarsen arith --fmg 1 \
        --inpaint-passes "$inpaint_passes" \
        --vram-util "$vram_util" \
        --rtol "$rtol" --maxiter 800 \
        --out-dtype "$out_dtype" \
        --stitch-out "$field_path" \
        --stitch-mask "$mask_path" \
        --cleanup-bands \
        "${schwarz_extra[@]}"

    local field_sha mask_sha range_json
    field_sha=$(digest "$field_path")
    mask_sha=$(digest "$mask_path")
    if [[ -x $FIXTURES_BIN ]]; then
        range_json=$("$FIXTURES_BIN" range "$field_path" "$mask_path")
    else
        range_json=$(jq -c --argjson shape "[$cm_nz,$cm_ny,$cm_nx]" '
            if has("observed_min") then
                {shape:$shape, count:.observed_sampled_count,
                 min:.observed_min, p05:.observed_p05, p50:.observed_p50, p95:.observed_p95,
                 max:.observed_max, span:.observed_span}
            else
                {shape:$shape, min:.stitched_min, max:.stitched_max, span:.stitched_span,
                 p05:(.stitched_min + 0.05 * .stitched_span),
                 p50:(.stitched_min + 0.50 * .stitched_span),
                 p95:(.stitched_min + 0.95 * .stitched_span)}
            end
        ' "$schwarz_dir/SCHWARZ_SUMMARY.json")
    fi
    printf '%s\n' "$range_json" | tee "$out/field_range.json"

    jq -n \
        --arg bin_dir "$(realpath -e "$bin_dir")" \
        --arg frame "$frame" \
        --arg ct "$ct" --arg ct_sha "$ct_sha" --argjson ct_shape "$ct_shape" \
        --argjson ct_origin "$ct_origin_xyz" --argjson ct_sp "$ct_voxel_um" \
        --arg fpath "$field_path" --arg fsha "$field_sha" \
        --arg mpath "$mask_path" --arg msha "$mask_sha" \
        --arg ppath "$pairs_in" --arg psha "$pairs_sha" --argjson afib "$alpha_fib" \
        --arg cdir "$compact_dir" --arg sdir "$schwarz_dir" \
        --argjson fshape "[$cm_nz,$cm_ny,$cm_nx]" \
        --argjson gorigin "[$cm_ox,$cm_oy,$cm_oz]" \
        --argjson gsp "$cm_sp" \
        --argjson fr "$range_json" '
        {schema:"sprezzatura-whole-scroll-phase-a-v1",
         bin_dir:$bin_dir, frame:$frame,
         ct:{path:$ct, sha256:$ct_sha, shape_zyx:$ct_shape},
         ct_grid:{origin_xyz:$ct_origin, spacing_xyz:[$ct_sp,$ct_sp,$ct_sp]},
         grid:{shape_zyx:$fshape, origin_xyz:$gorigin, spacing_xyz:[$gsp,$gsp,$gsp]},
         field:{path:$fpath, sha256:$fsha},
         mask:{path:$mpath, sha256:$msha},
         compact_dir:$cdir, schwarz_dir:$sdir,
         field_range:$fr}
        + if $ppath != "" then {pairs:{path:$ppath, sha256:$psha, alpha_fib:$afib}} else {} end' > "$out/PHASE_A_RECEIPT.json.tmp"
    mv "$out/PHASE_A_RECEIPT.json.tmp" "$out/PHASE_A_RECEIPT.json"
    echo "[phase-a] DONE receipt=$out/PHASE_A_RECEIPT.json"
}

cmd_extract() {
    local run_dir="" levels_spec="" bin_dir=""
    local z_band_planes=72 z_overlap_planes=16 sheet_lock=1
    local pitch_um="" offsets_um="" sheet_step="1.0"
    local do_audit=0 max_err="0.05" max_stretch="2.0"

    while (($# > 0)); do
        case $1 in
            --run) need_arg $# "$1"; run_dir=$2; shift 2 ;;
            --levels) need_arg $# "$1"; levels_spec=$2; shift 2 ;;
            --bin-dir) need_arg $# "$1"; bin_dir=$2; shift 2 ;;
            --z-band-planes) need_arg $# "$1"; z_band_planes=$2; shift 2 ;;
            --z-overlap-planes) need_arg $# "$1"; z_overlap_planes=$2; shift 2 ;;
            --sheet-lock) need_arg $# "$1"; sheet_lock=$2; shift 2 ;;
            --pitch-um) need_arg $# "$1"; pitch_um=$2; shift 2 ;;
            --offsets-um) need_arg $# "$1"; offsets_um=$2; shift 2 ;;
            --sheet-step) need_arg $# "$1"; sheet_step=$2; shift 2 ;;
            --audit) do_audit=1; shift ;;
            --max-error-sheets) need_arg $# "$1"; max_err=$2; shift 2 ;;
            --max-stretch) need_arg $# "$1"; max_stretch=$2; shift 2 ;;
            -h|--help) usage; exit 0 ;;
            *) fail "unknown extract option: $1" ;;
        esac
    done

    [[ -n $run_dir ]] || fail "--run is required"
    [[ -n $levels_spec ]] || fail "--levels is required (csv or auto:N)"
    run_dir=$(realpath -e "$run_dir") || fail "missing --run dir: $run_dir"
    local receipt="$run_dir/PHASE_A_RECEIPT.json"
    [[ -f $receipt ]] || fail "missing PHASE_A_RECEIPT.json in $run_dir"

    if [[ -z $bin_dir ]]; then
        bin_dir=$(jq -er '.bin_dir // "build/release"' "$receipt")
    fi
    resolve_bins "$bin_dir" ""

    if [[ -z $pitch_um ]]; then
        pitch_um=$(jq -er '.ct_grid.spacing_xyz[0]' "$receipt")
    fi
    if [[ -z $offsets_um ]]; then
        offsets_um=$(jq -nr --argjson p "$pitch_um" '"-\($p),0,\($p)"')
    fi

    local level_list=()
    if [[ $levels_spec == auto:* ]]; then
        local n_auto=${levels_spec#auto:}
        [[ $n_auto =~ ^[1-9][0-9]*$ ]] || fail "invalid auto:N spec: $levels_spec"
        mapfile -t level_list < <(jq -er --argjson n "$n_auto" '
            .field_range as $r |
            ($r.p05 // $r.min) as $lo | ($r.p95 // $r.max) as $hi |
            [range(1; $n + 1) | $lo + (. * ($hi - $lo) / ($n + 1))] | .[]
        ' "$receipt")
    else
        mapfile -t level_list < <(jq -nr --arg s "$levels_spec" \
            '$s | split(",") | map(gsub("^ +| +$";"")) | map(select(length>0)) | map(tonumber) | .[]')
    fi
    ((${#level_list[@]} > 0)) || fail "no target levels resolved"

    local sheets_dir="$run_dir/sheets"
    mkdir -p "$sheets_dir"
    local summary='[]'
    local idx=0 audit_failures=0
    for lvl in "${level_list[@]}"; do
        local sdir="$sheets_dir/level_${idx}"
        local cfg_file="$sheets_dir/extract_${idx}.json"
        jq --argjson lvl "$lvl" --argjson pitch "$pitch_um" --arg offs "$offsets_um" \
           --argjson step "$sheet_step" --argjson sl "$sheet_lock" \
           --argjson zb "$z_band_planes" --argjson zo "$z_overlap_planes" '
            {schema:"sprezzatura-sheet-extract-v1",
             field:.field, mask:.mask,
             ct:{path:.ct.path, sha256:.ct.sha256}, ct_grid:.ct_grid,
             grid:{origin_xyz:.grid.origin_xyz, spacing_xyz:.grid.spacing_xyz},
             sheet_step:$step, level:$lvl, pitch_um:$pitch,
             offsets_um:($offs | split(",") | map(tonumber)),
             fibre_align:{solver:"auto"},
             sheet_lock:(if $sl == 1 then {enabled:true,mesh_max_stretch:1.45,pixel_max_stretch:1.45} else false end)}
            + (if $zb > 0 then {z_band_planes:$zb, z_overlap_planes:$zo} else {} end)
        ' "$receipt" > "$cfg_file"

        rm -rf "$sdir"
        echo "[phase-b] extracting level[$idx]=$lvl -> $sdir"
        "$SPZ_BIN" extract-sheet --config "$cfg_file" --output "$sdir"

        local tdirs=()
        if [[ -d $sdir/tifxyz ]]; then
            tdirs+=("$sdir/tifxyz")
        elif [[ -d $sdir/tiles ]]; then
            local td
            for td in "$sdir"/tiles/*/tifxyz; do
                [[ -d $td ]] && tdirs+=("$td")
            done
        fi
        ((${#tdirs[@]} > 0)) || fail "no tifxyz generated for level $lvl"

        local td
        for td in "${tdirs[@]}"; do
            local tag="level_${idx}"
            if [[ $td == */tiles/*/tifxyz ]]; then
                tag="${tag}_$(basename "$(dirname "$td")")"
            fi
            local v_status="SKIPPED" a_status="SKIPPED" a_err="null" a_st="null"
            if ((do_audit == 1)); then
                v_status=$("$SPZ_BIN" verify-tifxyz --source "$td" | jq -er .status)
                [[ $v_status == "PASS" ]] || fail "verify-tifxyz failed for $td ($v_status)"
                local acfg="$sheets_dir/audit_${tag}.json"
                local aout="$sheets_dir/audit_${tag}_out"
                rm -rf "$aout"
                jq --arg t "$td" --argjson lvl "$lvl" --argjson pitch "$pitch_um" \
                   --argjson step "$sheet_step" --argjson me "$max_err" --argjson ms "$max_stretch" '
                    {schema:"sprezzatura-surface-audit-v1",
                     field:.field, mask:.mask,
                     ct:{path:.ct.path, sha256:.ct.sha256},
                     grid:{origin_xyz:.grid.origin_xyz, spacing_xyz:.grid.spacing_xyz},
                     tifxyz:$t, sheet_step:$step, level:$lvl, pitch_um:$pitch,
                     max_error_sheets:$me, max_stretch:$ms}
                ' "$receipt" > "$acfg"
                local ares
                if ares=$("$SPZ_BIN" audit-surface --config "$acfg" --output "$aout"); then
                    :
                fi
                if [[ -f $aout/AUDIT.json ]]; then
                    a_status=$(jq -r '.status // "FAILED"' "$aout/AUDIT.json")
                    a_err=$(jq -r '.max_error_sheets // null' "$aout/AUDIT.json")
                    a_st=$(jq -r '.max_stretch // null' "$aout/AUDIT.json")
                    if ! jq -e '.status=="NUMERICAL_CHECKS_PASSED" and .support_checked==true and .physical_acceptance==false' "$aout/AUDIT.json" >/dev/null; then
                        audit_failures=$((audit_failures + 1))
                    fi
                elif [[ -n $ares ]]; then
                    a_status=$(jq -r '.status // "FAILED"' <<< "$ares" 2>/dev/null || echo "FAILED")
                    audit_failures=$((audit_failures + 1))
                else
                    a_status="FAILED"
                    audit_failures=$((audit_failures + 1))
                fi
            fi
            summary=$(jq --arg tag "$tag" --argjson lvl "$lvl" --arg td "$td" \
                --arg vs "$v_status" --arg as "$a_status" --argjson ae "$a_err" --argjson ast "$a_st" \
                '. + [{tag:$tag, level:$lvl, tifxyz:$td, verify:$vs, audit:$as, max_error_sheets:$ae, max_stretch:$ast}]' \
                <<< "$summary")
        done
        idx=$((idx + 1))
    done

    jq -n --argjson sheets "$summary" --argjson failures "$audit_failures" \
        '{schema:"sprezzatura-whole-scroll-phase-b-v1", count:($sheets|length), audit_failures:$failures, sheets:$sheets}' \
        > "$sheets_dir/EXTRACT_SUMMARY.json.tmp"
    mv "$sheets_dir/EXTRACT_SUMMARY.json.tmp" "$sheets_dir/EXTRACT_SUMMARY.json"
    cat "$sheets_dir/EXTRACT_SUMMARY.json"
    if ((do_audit == 1 && audit_failures > 0)); then
        fail "$audit_failures sheet audit(s) failed; see $sheets_dir/EXTRACT_SUMMARY.json"
    fi
}

sub=${1:-}
case $sub in
    solve) shift; cmd_solve "$@" ;;
    extract) shift; cmd_extract "$@" ;;
    -h|--help|"") usage; exit 0 ;;
    *) fail "unknown subcommand: $sub (expected solve or extract)" ;;
esac
