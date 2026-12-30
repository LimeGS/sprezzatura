#!/usr/bin/env bash
set -euo pipefail
binary=$(realpath "$1")
temp=$(mktemp -d "$2/workflow-XXXXXXXX")
trap 'rm -rf -- "$temp"' EXIT
mkdir "$temp/empty"

# Only the harness uses system utilities. No interpreter or command
# discovery is available on the PATH passed to the executable.
invoke() {
    env -i PATH="$temp/empty" HOME="$temp" LC_ALL=C \
        ASAN_OPTIONS="${ASAN_OPTIONS-}" UBSAN_OPTIONS="${UBSAN_OPTIONS-}" "$binary" "$@"
}
reject() {
    local rc=0
    invoke "$@" >"$temp/out" 2>"$temp/err" || rc=$?
    if [[ $rc != 1 ]]; then echo "expected rejection: $* (got $rc)" >&2; exit 1; fi
}
invoke doctor | grep -q '"python_required":false'
invoke wfrows --help >"$temp/help"
invoke wfrows -h >"$temp/short-help"
cmp "$temp/help" "$temp/short-help"
# The terminal wrapper owns diagnostics and events. An unconverged
# checkpoint remains readable and has the prepared solver's exit code 2.
ramp=$(dirname "$0")/../../engine/tests/ramp.rows
reject wfrows --events solve "$temp/missing" "$temp/rows" 8
test ! -s "$temp/out"
grep -q '^open:' "$temp/err"
invoke wfrows --events solve "$ramp" "$temp/rows" 1 >"$temp/checkpoint" 2>"$temp/event"
grep -q '"event":"IterationCommitted","iterations":1,' "$temp/event"
code=0
invoke wfrows verify "$ramp" "$temp/rows" >"$temp/verified" || code=$?
test "$code" = 2
cmp "$temp/checkpoint" "$temp/verified"
invoke wfrows resume "$ramp" "$temp/rows" 8 | grep -q '"converged":true'
invoke demo --output "$temp/demo" | grep -q '"status":"COMPLETE"'
d=$temp/demo
cat >"$d/square.obj" <<'OBJ'
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
f 1 2 3
f 1 3 4
OBJ
echo '{"schema":"sprezzatura-chart-v1","mesh":"square.obj","method":"mvc"}' >"$d/chart.json"
invoke prepare-chart --config "$d/chart.json" --output "$d/chart" | grep -q '"physical_acceptance":false'
test -s "$d/chart/parent.npy"
test -s "$d/chart/boundary.npy"
for bad in 's/chart-v1/chart-v2/' 's/mvc/bad/'; do
    sed "$bad" "$d/chart.json" >"$d/bad.json"
    reject prepare-chart --config "$d/bad.json" --output "$d/invalid"
done
cat >"$d/seed.json" <<'JSON'
{
  "schema":"sprezzatura-native-v1","frame":"synthetic/plane",
  "calibration":"Unit square","sheet_step":1,
  "grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[2,2,2]},
  "mesh":"square.obj","surface":{"flattening":"slim","seed":"mvc","pitch_um":0.5}
}
JSON
invoke run --config "$d/seed.json" --output "$d/seed" >"$temp/result"
invoke verify --output "$d/seed" >"$temp/result"
sed 's/"slim"/"lscm"/' "$d/seed.json" >"$d/bad.json"
reject plan --config "$d/bad.json"
original=$d/run
cat >"$d/audit.json" <<'JSON'
{
  "schema":"sprezzatura-surface-audit-v1",
  "tifxyz":"run/render/data/tifxyz",
  "ct":"ct.npy",
  "field":"run/field/data/field.npy",
  "mask":"run/field/data/observed.npy",
  "grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
  "level":2.15,"sheet_step":1,"pitch_um":1,
  "max_error_sheets":0.001,"max_stretch":1.01
}
JSON
invoke audit-surface --config "$d/audit.json" --output "$d/audit" >"$temp/audit"
test -s "$temp/audit"
for operation in spiral-quality audit-surface recover-field extract-range join-ranges cut-range; do
    reject "$operation" --config "$d/audit.json" --output "$d/rejected" --unknown
    test ! -e "$d/rejected"
done

# Exercise the public field interfaces with an empty PATH. The explicit
# axis tests the configuration and turn handoff on a small planar volume.
cat >"$d/calibration.json" <<'JSON'
{"field":"run/field/data/field.npy","spacing_xyz_um":[1.5,2.75,3.75],
 "umbilicus":[[0,0,0],[0,0,18.75]],"sheet_step":1,"h":1}
JSON
invoke calibrate-spiral --config "$d/calibration.json" --output "$d/calibrated" >"$temp/calibration"
test -s "$d/calibrated/turn.json"
grep -q 'winding-native-spiral-calibration-v1' "$temp/calibration"
cat >"$d/crossings.json" <<'JSON'
{"schema":"sprezzatura-native-crossings-v1","field":"run/field/data/field.npy",
 "grid":{"shape_zyx":[6,8,32],"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
 "sheet_step":1,"fit_voxel_um":1,"seed_spacing":4,"max_ray_um":80,"edge_trim":0}
JSON
invoke export-spiral-crossings --config "$d/crossings.json" --output "$d/crossings" >"$temp/rays"
grep -q '"rays":64' "$temp/rays"
grep -q '"crossings":384' "$temp/rays"
invoke --help >"$temp/help"
invoke -h | cmp - "$temp/help"
invoke --version | grep -q sprezzatura-sdk-catalogue-v1
invoke prepared resume --help | grep -q -- --until
invoke scroll run -h | grep -q -- --keep-sweeps
invoke scroll merge --help >"$temp/merge-help"
if grep -Eq -- '--(source|iterations)' "$temp/merge-help"; then exit 1; fi
reject scroll merge --config "$d/recipe.json" --output "$temp/bad-merge" --iterations 0
test ! -e "$temp/bad-merge"
for tool in export-uvw correct-field calibrate-spiral export-spiral-crossings; do
    grep -q "$tool" "$temp/help"
    reject "$tool" --config "$d/calibration.json" --output "$d/bad" --unknown 3
    reject scroll "$tool" --config "$d/calibration.json" --output "$d/bad"
    test ! -e "$d/bad"
done
config=$d/recipe.json
invoke inspect --source "$d/ct.npy" | grep -Fq '[6,8,32]'
invoke plan --config "$config" | grep -Fq '["prepare","field","mesh","flatten","render"]'
invoke verify-tifxyz --source "$original/render/data/tifxyz" | grep -q '"status":"PASS"'
invoke verify --output "$original" | grep -q '"physical_review":"unassessed"'
invoke hash --source "$d/ct.npy" | grep -q "$(sha256sum "$d/ct.npy" | cut -d' ' -f1)"
reject run --output "$original" --config "$config"
reject run --config "$config" --output "$temp/no" --until unknown
reject run --output "$temp/no" --config "$config" --iterations 1 --native-iterations 2
reject run --output "$temp/no" --config "$config" --unknown 3
test ! -e "$temp/no"

cursor=$temp/cursor
invoke run --config "$config" --output "$cursor" --iterations 0 | grep -q '"reason":"iteration_limit"'
result=0
invoke verify --output "$cursor" > "$temp/paused" || result=$?
test "$result" = 3
grep -q '"status":"PAUSED"' "$temp/paused"
mv "$cursor/state/CURRENT" "$temp/good"
printf invalid >"$cursor/state/CURRENT"
reject verify --output "$cursor"
mv "$temp/good" "$cursor/state/CURRENT"
touch "$cursor/STOP"
invoke resume --output "$cursor" | grep -q '"reason":"stop"'
rm "$cursor/STOP"
invoke resume --output "$cursor" --until field | grep -q '"last_stage":"field"'
invoke resume --output "$cursor" --until prepare | grep -q '"status":"PAUSED"'
test ! -e "$cursor/mesh"
invoke resume --output "$cursor" | grep -q '"status":"COMPLETE"'
invoke status --output "$cursor" | grep -q '"last_stage":"render"'
cmp "$original/field/data/field.npy" "$cursor/field/data/field.npy"
cmp "$original/render/receipt.json" "$cursor/render/receipt.json"

mv "$cursor/PLAN.json" "$temp/plan"
echo '{"stages":[]}' >"$cursor/PLAN.json"
reject status --output "$cursor"
reject resume --output "$cursor"
mv "$temp/plan" "$cursor/PLAN.json"
mv "$cursor/render/receipt.json" "$temp/receipt"
sed 's/-1\.5/-1.6/' "$temp/receipt" >"$cursor/render/receipt.json"
reject verify --output "$cursor"
mv "$temp/receipt" "$cursor/render/receipt.json"
printf tampered >> "$cursor/field/data/field.npy"
reject verify --output "$cursor"
reject resume --output "$cursor"
invoke field --source "$d/ct.npy" --voxel-um 1 --sheet-step 1 --frame test \
    --calibration synthetic --output "$temp/direct" | grep -q '"converged":true'
cat >"$d/inline.json" <<'EOF'
{"schema":"sprezzatura-inline-v1","source":"ct.npy","voxel-um":1,
 "sheet-step":1,"frame":"test","calibration":"synthetic"}
EOF
invoke run --config "$d/inline.json" --output "$temp/inline" | grep -q '"converged":true'
cmp "$temp/direct/field/data/field.npy" "$temp/inline/field/data/field.npy"
sed 's/1,"frame"/1,"unrecognized":0,"frame"/' "$d/inline.json" > "$d/invalid.json"
reject plan --config "$d/invalid.json"
printf tampered >> "$d/ct.npy"
reject verify --output "$original"
reject resume --output "$original"

# --- Expanded CLI coverage: help, resources, logs/monitor/report, inline options,
#     reconstruct, benchmark, standalone geometry/mesh/scroll/prepared/project commands ---
invoke demo --output "$temp/d2" > /dev/null
d2=$temp/d2
cat >"$d2/square.obj" <<'OBJ'
v 0 0 0
v 2 0 0
v 2 2 0
v 0 2 0
v 1 1 0
f 1 2 5
f 2 3 5
f 3 4 5
f 4 1 5
OBJ

# Help and version paths
invoke >"$temp/noarg-help"
grep -q 'Sprezzatura' "$temp/noarg-help"
invoke scroll verify --help | grep -q -- '--chunk'
invoke worker --help | grep -q -- '--queue'
invoke mcp --help | grep -q 'mcp --root'
invoke run --help | grep -q -- '--config'
reject nonexistent-cmd --help
reject "two words" --help

# Resources inspect (plain & --json & error)
invoke resources inspect | grep -q '"cpu_threads"'
invoke resources inspect --json | grep -q '"cpu_threads"'
reject resources
reject resources bogus

# Logs, report, and monitor on a real CLI event log
invoke run --config "$d2/recipe.json" --output "$temp/logged" > /dev/null
invoke report --output "$temp/logged" | grep -q '"status"'
invoke report --log "$temp/logged.events.jsonl" | grep -q '"status"'
invoke logs --output "$temp/logged" > "$temp/logs_plain"
test -s "$temp/logs_plain"
invoke logs --log "$temp/logged.events.jsonl" --level DEBUG --attempt all \
    --stage prepare --component pipeline.prepare --json --heartbeats > "$temp/logs_json"
invoke logs --log "$temp/logged.events.jsonl" --attempt 1 > "$temp/logs_att1"
reject logs --log "$temp/logged.events.jsonl" --attempt 0
reject logs --output "$temp/logged" --log "$temp/logged.events.jsonl"
reject logs
invoke monitor --output "$temp/logged" --once | grep -q '"state"'
invoke monitor --log "$temp/logged.events.jsonl" --interval 0.05 > "$temp/mon_desc"
test -s "$temp/mon_desc"
reject monitor --log "$temp/logged.events.jsonl" --interval 0.01

# Inline CLI & inline JSON expansion with all new options
invoke plan --source "$d2/ct.npy" --voxel-um 1 --sheet-step 1 --frame test --calibration synthetic \
    --threshold 128 --level 2.15 --pitch-um 1 --flattening fibre-slim --extractor surface-nets \
    --sheet-lock --slab-cells 2 --surface-precision fp64 --tiff-compression-level 3 \
    --device cpu --preconditioner jacobi --dtype float64 --method schwarz --mode resident \
    --rtol 1e-6 --maxiter 50 --workers 1 --chunk 16 --halo 1 --coarse-factor 2 \
    --reserve-bytes 0 --local-rtol 1e-8 --local-maxiter 200 | grep -q 'PLANNED'
invoke plan --source "$d2/ct.npy" --voxel-um 1 --sheet-step 1 --frame test --calibration synthetic \
    --method relations --robust-delta 1.0 | grep -q 'PLANNED'
invoke plan --source "$d2/ct.npy" --voxel-um 1 --sheet-step 1 --frame test --calibration synthetic \
    --mode session --block-size 16 --spill-rows | grep -q 'PLANNED'
cat >"$d2/inline_full.json" <<'EOF'
{"schema":"sprezzatura-inline-v1","source":"ct.npy","voxel-um":1,"sheet-step":1,
 "frame":"test","calibration":"synthetic","level":2.15,"pitch-um":1,
 "flattening":"fibre-slim","extractor":"surface-nets","sheet-lock":true,
 "slab-cells":2,"surface-precision":"fp64","tiff-compression-level":3,
 "method":"schwarz","local-rtol":1e-8,"local-maxiter":200}
EOF
invoke plan --config "$d2/inline_full.json" | grep -q 'PLANNED'
cat >"$d2/inline_spill.json" <<'EOF'
{"schema":"sprezzatura-inline-v1","source":"ct.npy","voxel-um":1,"sheet-step":1,
 "frame":"test","calibration":"synthetic","mode":"session","spill-rows":true}
EOF
invoke plan --config "$d2/inline_spill.json" | grep -q 'PLANNED'
cat >"$d2/inline_bad_str.json" <<'EOF'
{"schema":"sprezzatura-inline-v1","source":"--bad","voxel-um":1,"sheet-step":1,"frame":"t","calibration":"s"}
EOF
reject plan --config "$d2/inline_bad_str.json"
cat >"$d2/inline_bad_num.json" <<'EOF'
{"schema":"sprezzatura-inline-v1","source":"ct.npy","voxel-um":"notnum","sheet-step":1,"frame":"t","calibration":"s"}
EOF
reject plan --config "$d2/inline_bad_num.json"

# Reconstruct CLI flags (happy paths + parser/validation coverage)
invoke reconstruct --ct "$d2/ct.npy" --voxel-um 1 --z-range 0:6 --origin 0,0,0 \
    --frame cli-recon --calibration synthetic --sheet-step 1 --threshold 128 \
    --device cpu --solver-device cpu --field-spacing-um 1 --chunk 16 --halo 1 \
    --preconditioner amg --rtol 1e-6 --maxiter 50 --local-rtol 1e-8 --local-maxiter 200 \
    --sweeps 5 --guards safe --robust-delta 0.5 --min-normal-rate 0.1 \
    --jump-guard-turns 0.5 --min-target-cosine 0.5 --max-sheet-fraction 0.45 \
    --level 2.15 --flatten fibre-slim --sheet-lock --surface-side verso --pixel-lock \
    --pitch-um 1 --offsets -0.5,0,0.5 --tiff-compression-level 3 --no-write-npy \
    --slab-cells 2 --audit --max-error-sheets 0.4 --max-stretch 3.0 \
    --until surfaces --output "$temp/cli_recon1" | grep -q '"status":"COMPLETE"'
invoke reconstruct --ct "$d2/ct.npy" --voxel-um 1 --crop 0:6,0:8,0:32 \
    --levels 1.65,2.65 --surface-precision fp64 --spill-rows --audit \
    --output "$temp/cli_recon2" | grep -q '"status":"COMPLETE"'
# Exercise all remaining reconstruct CLI flag parsers (rejected quickly inside reconstruct())
reject reconstruct --ct "$d2/ct.npy" --voxel-um 1 --level-range -1:0 --batch-size 1 \
    --spiral --turns 2 --umbilicus "0,0,0;0,0,6" --handedness +1 --phase 0.25 \
    --columns 32 --stitch --stitch-tolerance-um 0.5 --recto-edges pair --recto-threshold 50 \
    --turn-metric-limit 0.5 --turn-metric-strict --unobserved-weight 0.1 \
    --wsm-window 32 --wsm-overlap 8 --wsm-batch 1 --wsm-ratio 2 --wsm-air-max 0 \
    --tracer qual --fibres-window 64 --fibres-border 16 --fibres-batch 1 \
    --fibres-precision fp32 --sheet-spacing-um 10 --pair-lags 16,32 \
    --output "$temp/cli_recon_flags"
reject reconstruct --ct "$d2/ct.npy" --voxel-um 1 --handedness -1 --stitch --output "$temp/cli_recon_h1"
reject reconstruct --ct "$d2/ct.npy" --voxel-um 1 --handedness 0 --output "$temp/cli_recon_h0"
reject reconstruct --ct "$d2/ct.npy" --voxel-um 1 --tiff-compression-level 0 --output "$temp/cli_recon_tl"
reject reconstruct --ct "$d2/ct.npy" --voxel-um 1 --z-range 1 --output "$temp/cli_recon_zr"
reject reconstruct --ct "$d2/ct.npy" --voxel-um 1 --level-range a:b --output "$temp/cli_recon_lr"
reject reconstruct --ct "$d2/ct.npy" --voxel-um 1 --crop 0:1,0:1 --output "$temp/cli_recon_cr"
reject reconstruct --ct "$d2/ct.npy" --voxel-um 1 --origin 1,2 --output "$temp/cli_recon_or"
reject reconstruct --ct "$d2/ct.npy" --voxel-um 1 --umbilicus 0,0,0 --output "$temp/cli_recon_um"
reject reconstruct --ct "$d2/ct.npy" --voxel-um 1 --chunk abc --output "$temp/cli_recon_ch"
reject reconstruct --ct "$d2/ct.npy" --voxel-um 1 --offsets 1,,2 --output "$temp/cli_recon_of"

# Benchmark CLI flags (fast synthetic run + parser/error coverage)
invoke benchmark --mode synthetic --stages mesh,slim --seconds 0.5 \
    --voxel-um 8.64 --field-spacing-um 17.28 --scroll-shape 64,64,64 --scroll-turns 2 \
    --occupied 0.5 --air 0 --device cpu --solver-device cpu --field-nodes 16 \
    --preconditioner jacobi --scroll-iterations 10 --mesh-nodes 24 --sheet-lock \
    --flatten slim --surface-precision auto --pitch-um 8.64 --keep --cuda-solver none \
    --output "$temp/cli_bench" | grep -q '"schema"'
reject benchmark --mode synthetic --air 300 --output "$temp/cli_bench_air"
reject benchmark --mode real --ct "$d2/ct.npy" --at 1,2 --output "$temp/cli_bench_at"
reject benchmark --mode real --ct "$d2/ct.npy" --at 2,3,4 --seconds 0.1 \
    --wsm-window 32 --wsm-stride 16 --wsm-ratio 2 --wsm-batch 1 \
    --tracer ridge --fibres-crop 64 --fibres-window 32 --fibres-border 8 \
    --fibres-batch 1 --fibres-precision fp32 --output "$temp/cli_bench_flags"

# Standalone mesh, geometry, extract-sheet, multi-turn, scroll, prepared & stage commands
invoke decimate-obj --input "$d2/square.obj" --factor 2 --output "$temp/cli_dec" | grep -q '"faces"'
invoke cut-handles --input "$d2/square.obj" --collar 0.2 --output "$temp/cli_cut" | grep -q '"genus"'
cat >"$d2/orient.json" <<'JSON'
{"schema":"grid-orientation-v1","grid":"ct.npy","spiral_outward_sense":"CW",
 "z_direction_is_top_to_bottom":false,"column_ranges":[[0,2],[2,8]]}
JSON
invoke orient-grid --config "$d2/orient.json" --output "$temp/cli_orient" | grep -q '"column_ranges"'
cat >"$d2/es.json" <<'JSON'
{"schema":"sprezzatura-sheet-extract-v1","field":"run/field/data/field.npy",
 "mask":"run/field/data/observed.npy","ct":"ct.npy",
 "grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
 "sheet_step":1,"level":2.15,"pitch_um":1,"offsets_um":[0],"write_npy":false}
JSON
invoke extract-sheet --config "$d2/es.json" --output "$temp/cli_es" | grep -q '"status":"COMPLETE"'
cat >"$d2/mt_bad.json" <<'JSON'
{"schema":"sprezzatura-multi-turn-v1","action":"bogus","manifest":"recipe.json"}
JSON
reject multi-turn --config "$d2/mt_bad.json" --output "$temp/cli_mt_bad"

cat >"$d2/scroll_tiles.json" <<'JSON'
{"schema":"sprezzatura-scroll-v1","shape_zyx":[6,8,32],"origin_xyz":[0,0,0],
 "level_spacing_um":1,"field_spacing_um":1,"tile_nodes":64,"overlap_nodes":16,
 "frame":"synthetic/planar","calibration":"four voxels per period","sheet_step":1,
 "observations":{"target":"run/prepare/data/target.npy","weights":"run/prepare/data/weights.npy",
                 "observed":"run/prepare/data/observed.npy"},"solver":{"rtol":1e-6}}
JSON
invoke scroll plan --config "$d2/scroll_tiles.json" | grep -q '"tiles"'
invoke scroll tiles --config "$d2/scroll_tiles.json" --output "$temp/cli_stiles" | grep -q '"status":"COMPLETE"'
invoke scroll verify --output "$temp/cli_stiles" --chunk 3 | grep -q '"global_converged":true'
reject scroll verify --output "$temp/cli_stiles" --chunk 0

cat >"$d2/ct_schwarz.json" <<'JSON'
{"schema":"sprezzatura-native-v1","frame":"synthetic/planar","calibration":"four voxels per period",
 "sheet_step":1,"grid":{"shape_zyx":[6,8,32],"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
 "ct":"ct.npy","solver":{"method":"schwarz","chunk":32,"rtol":1e-8}}
JSON
invoke scroll prepare --config "$d2/ct_schwarz.json" --output "$temp/cli_sprep" | grep -q '"status":"COMPLETE"'
cat >"$d2/grid_schwarz.json" <<'JSON'
{"schema":"sprezzatura-native-v1","frame":"synthetic/planar","calibration":"four voxels per period",
 "sheet_step":1,"grid":{"shape_zyx":[6,8,32],"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
 "observations":{"target":"run/prepare/data/target.npy","weights":"run/prepare/data/weights.npy",
                 "observed":"run/prepare/data/observed.npy"},"solver":{"method":"schwarz","chunk":32,"rtol":1e-8}}
JSON
invoke scroll solve --config "$d2/grid_schwarz.json" --sweeps 1 --keep-sweeps 1 --output "$temp/cli_ssolve" | grep -q '"status":"COMPLETE"'
invoke scroll verify --config "$d2/grid_schwarz.json" --output "$temp/cli_ssolve" | grep -q '"global_converged":true'
reject scroll solve --config "$d2/grid_schwarz.json" --keep-sweeps 0 --output "$temp/cli_ssolve_bad"

cat >"$d2/prep_obs.json" <<'JSON'
{"schema":"sprezzatura-native-v1","frame":"synthetic/planar","calibration":"four voxels per period",
 "sheet_step":1,"grid":{"shape_zyx":[6,8,32],"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
 "observations":{"target":"run/prepare/data/target.npy","weights":"run/prepare/data/weights.npy",
                 "observed":"run/prepare/data/observed.npy"},"solver":{"mode":"session","maxiter":1000}}
JSON
invoke prepared build --config "$d2/prep_obs.json" --engine native --iterations 0 --output "$temp/cli_pbuild" | grep -q '"status":"PAUSED"'
invoke prepared resume --output "$temp/cli_pbuild" | grep -q '"status":"COMPLETE"'
invoke prepared verify --output "$temp/cli_pbuild" | grep -q '"status":"COMPLETE"'
reject prepared build --config "$d2/prep_obs.json" --engine python --output "$temp/cli_pbuild_bad"
reject prepared bogus --output "$temp/cli_p_bogus"

invoke export-sheets --config "$d2/recipe.json" --output "$temp/cli_exsheets" | grep -q '"status":"COMPLETE"'
sed -e 's/"spacing_xyz"/"origin_xyz":[0,0,0],"spacing_xyz"/' -e 's/"level":2.15/"levels":[2.15,3.15]/' \
    "$d2/recipe.json" > "$d2/sheets.json"
invoke sheets --config "$d2/sheets.json" --output "$temp/cli_sheets" | grep -q '"status":"COMPLETE"'
cat >"$d2/vol_cli.json" <<'JSON'
{"schema":"sprezzatura-volume-v1","source":"ct_schwarz.json",
 "surface":{"level":2.15,"slab_cells":2,"pitch_um":1.0,"offsets_um":[0]}}
JSON
invoke scroll run --config "$d2/vol_cli.json" --sweeps 2 --keep-sweeps 1 --output "$temp/cli_srun" | grep -q '"status":"COMPLETE"'
cat >"$d2/merge_cli.json" <<'JSON'
{"schema":"sprezzatura-native-v1","frame":"synthetic/planar","calibration":"four voxels per period",
 "sheet_step":1,"grid":{"shape_zyx":[6,8,32],"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
 "merge":{"join":"none","overlap":0,"tiles":[{"lo":[0,0,0],"field":"run/field/data/field.npy"}]}}
JSON
invoke scroll merge --config "$d2/merge_cli.json" --output "$temp/cli_smerge" | grep -q '"status":"COMPLETE"'
mkdir "$temp/empty_pyr"
reject build-pyramid --component "$temp/empty_pyr" --output "$temp/cli_pyr_bad"
echo '{"schema":"bad"}' >"$d2/bad_rec.json"
reject recover-field --config "$d2/bad_rec.json" --output "$temp/cli_rec_bad"

# CLI rejection & error-handling branches
reject remote
reject remote bogus
reject remote call --tool x --arguments '{}' --file "$d2/recipe.json"
reject scroll
reject scroll bogus
reject infer --provider /bin/sh --config "$d2/recipe.json" --checkpoint "$d2/ct.npy" --model bogus --output "$temp/bad_inf"
reject infer-tiles --provider /bin/sh --config "$d2/recipe.json" --checkpoint "$d2/ct.npy" --model fibre-maps --output "$temp/bad_it"
reject fibres --provider /bin/sh --config "$d2/recipe.json" --checkpoint "$d2/ct.npy" --precision-profile "$d2/recipe.json" --output "$temp/bad_fib"
reject winding --provider /bin/sh --config "$d2/recipe.json" --checkpoint "$d2/ct.npy" --output "$temp/bad_win"
reject reconstruct --ct "$d2/ct.npy" --voxel-um 1 --wsm "$d2/ct.npy" --output "$temp/bad_mw"
reject benchmark --mode synthetic --seconds 0.1 --output "$temp/bad_ocs"
reject scroll merge --config "$d2/recipe.json" --output "$temp/bad_sm_nomerge"
reject prepared build --config "$d2/recipe.json" --engine native --output "$temp/bad_pb_noobs"
invoke prepare --config "$d2/recipe.json" --output "$temp/cli_prep_only" | grep -q '"last_stage":"prepare"'
reject fetch-zarr --config "$d2/recipe.json" --output "$temp/bad_fz"
reject run --config "$d2/recipe.json" --output "$temp/."
reject unknown-cli-cmd --output "$temp/bad_u"
reject prepare --config "$d2/recipe.json" --until field --output "$temp/bad_pu"
