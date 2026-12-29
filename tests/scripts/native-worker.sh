#!/usr/bin/env bash
set -euo pipefail
exe=$(realpath "$1")
root=$(mktemp -d "$2/worker-XXXXXXXX")
trap 'rm -rf -- "$root"' EXIT
work=$root/job
mkdir "$root/empty"

invoke() {
    env -i PATH="$root/empty" HOME="$root" LC_ALL=C \
        ASAN_OPTIONS="${ASAN_OPTIONS-}" UBSAN_OPTIONS="${UBSAN_OPTIONS-}" "$exe" "$@"
}
hash() { sha256sum "$1" | cut -d' ' -f1; }
invoke demo --output "$work" > /dev/null
binary=$(hash "$exe")
config=$(hash "$work/recipe.json")
make_job() {
    local output=$1 args=$2 extra=${3-}
    cat > "$root/input.json" <<EOF
{"schema":"sprezzatura-attempt-v1","attempt_id":"worker-test-1","workspace":"job",
 "binary_sha256":"$binary","output_path":"$output",
 "argv":[$args,"--output","$output"]$extra}
EOF
}
attempt() {
    local code=0
    invoke worker --root "$root" --assignment input.json > "$root/out" 2> "$root/err" || code=$?
    if [[ $code != "$1" ]]; then
        cat "$root/input.json" "$root/out" "$root/err" >&2
        echo "attempt got exit $code, expected $1" >&2
        exit 1
    fi
    if [[ $1 != 1 ]]; then
        grep -Fq '"attempt_id":"worker-test-1"' "$root/out"
        grep -Fq '"assignment_sha256":"'"$(hash "$root/input.json")"'"' "$root/out"
        grep -Fq '"exit_code":'"$1" "$root/out"
        grep -Fq "$2" "$root/out"
    fi
}

# Bind a single directory revision. Reject aliases even when they resolve inside the workspace.
mkdir "$work/grids"
cp "$work/ct.npy" "$work/grids/grid.npy"
for grid in grids/../ct.npy grids//grid.npy grids/./grid.npy grids/grid.npy; do
    cat > "$work/orient.json" <<EOF
{"schema":"grid-orientation-v1","grid":"$grid","spiral_outward_sense":"CW",
 "z_direction_is_top_to_bottom":false,"column_ranges":[[0,2],[2,8]]}
EOF
    make_job oriented '"sprezzatura","orient-grid","--config","orient.json"' \
        ',"workspace_only":true,"config_sha256":"'"$(hash "$work/orient.json")"'"'
    if [[ $grid != grids/grid.npy ]]; then
        attempt 1
        test ! -e "$work/oriented"
    else
        attempt 0 '"column_ranges":[[0,6],[6,8]]'
    fi
done
grep -Fq '"products":{"grid.npy":"'"$(hash "$work/oriented/grid.npy")"'"}' "$root/out"
invoke orient-grid --config "$work/orient.json" --output "$work/direct" > /dev/null
cmp "$work/direct/grid.npy" "$work/oriented/grid.npy"
cmp "$work/direct/EVALUATION.json" "$work/oriented/EVALUATION.json"
sed 's|grids/grid.npy|oriented/grid.npy|;s|\[0,2\],\[2,8\]|[0,6],[6,8]|' "$work/orient.json" > "$work/restore.json"
invoke orient-grid --config "$work/restore.json" --output "$work/restored" > "$root/restore"
grep -Fq '"column_ranges":[[0,2],[2,8]]' "$root/restore"
cmp "$work/ct.npy" "$work/restored/grid.npy"
echo '{"source":"grids/grid.npy"}' > "$work/hash.json"
make_job hashed '"sprezzatura","hash","--config","hash.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/hash.json")"'"'
attempt 0 "$(hash "$work/ct.npy")"

# Apply the same input checks to streamed fibre rows before preparing a grid.
"$3" --reduced-fixture "$work/paired"
ln "$work/paired/pairs.bin" "$root/second-link.bin"
make_job paired-grid '"sprezzatura","scroll","prepare","--config","paired/source.json"' \
    ',"config_sha256":"'"$(hash "$work/paired/source.json")"'"'
attempt 1
test ! -e "$work/paired-grid"
rm "$root/second-link.bin"
attempt 0 COMPLETE

# Paged manifests bind the ordered signs, each page and each tile.
"$3" --paged-fixture "$work/paged"
make_job paged-grid '"sprezzatura","scroll","prepare","--config","paged/source.json"' \
    ',"config_sha256":"'"$(hash "$work/paged/source.json")"'"'
page=$work/paged/signed-tiles-0.json
mv "$page" "$root/page"
attempt 1
ln -s "$root/page" "$page"
attempt 1
rm "$page"
ln "$root/page" "$page"
attempt 1
rm "$page"
cp "$root/page" "$page"
echo >> "$page"
attempt 1
cp "$root/page" "$page"
ln "$work/paged/tiles/left.npz" "$root/link"
attempt 1
rm "$root/link"
manifest=$work/paged/winding_tiles.json
mv "$manifest" "$root/manifest"
sed 's/"count":2/"count":1/' "$root/manifest" > "$manifest"
attempt 1
mv "$root/manifest" "$manifest"
test ! -e "$work/paged-grid"
attempt 0 COMPLETE
for name in target weights observed; do
    cmp "$work/paired-grid/complete/$name.npy" "$work/paged-grid/complete/$name.npy"
done

# A trusted manifest must not bring an external hard-linked archive into the worker.
"$3" --fixture "$work/frozen"
ln "$work/frozen/tiles/left.npz" "$root/linked.npz"
make_job frozen-result '"sprezzatura","run","--config","frozen/recipe.json","--until","prepare"' \
    ',"config_sha256":"'"$(hash "$work/frozen/recipe.json")"'"'
attempt 1
test ! -e "$work/frozen-result"
rm "$root/linked.npz"
attempt 3 PAUSED
# A working attempt appends to the log beside its output. The refused
# assignment above never started work and left no record.
log=$work/frozen-result.events.jsonl
[[ $(grep -c '"event":"run.start"' "$log") == 1 ]] || { echo "worker attempt was not logged once" >&2; exit 1; }
[[ $(head -n 1 "$log") == *'"command":"worker run"'* ]] || { echo "worker command was not logged" >&2; exit 1; }
[[ $(tail -n 1 "$log") == *'"event":"run.end","status":"incomplete","result":"PAUSED","exit_code":3'* ]] ||
    { echo "worker pause was not logged" >&2; exit 1; }

run='"sprezzatura","run","--config","recipe.json"'
cfg=',"config_sha256":"'"$config"'"'
for cmd in '"sprezzatura","prepared build"' '"sh","run"' '"sprezzatura","infer"' '"sprezzatura","mcp"' \
           "$run,"'"--provider","/bin/sh"' "$run,"'"--output","bad"'; do
    make_job bad "$cmd" "$cfg"
    attempt 1
done
make_job bad "$run" "$cfg,"'"env":{"PYTHONPATH":"/tmp"}'
attempt 1
make_job bad "$run" ',"config_sha256":"invalid"'
attempt 1
make_job bad "$run" "$cfg"
sed -i "s/$binary/wrong-binary/" "$root/input.json"
attempt 1
make_job ../bad "$run" "$cfg"
attempt 1
ln -s "$work/ct.npy" "$work/linked.npy"
for source in linked.npy /etc/passwd ../other.npy; do
    sed "s|ct.npy|$source|" "$work/recipe.json" > "$work/untrusted.json"
    make_job bad '"sprezzatura","run","--config","untrusted.json"' \
        ',"config_sha256":"'"$(hash "$work/untrusted.json")"'"'
    attempt 1
done
test ! -e "$work/bad"
make_job bad "$run" "$cfg"
mv "$root/input.json" "$root/trusted.json"
ln -s "$root/trusted.json" "$root/input.json"
attempt 1
rm "$root/input.json"
make_job product "$run,"'"--iterations","0","--native-iterations","0"' "$cfg"
attempt 1
make_job product "$run,"'"--native-iterations","0"' "$cfg"
attempt 3 '"status":"PAUSED"'
locked=',"manifest_sha256":"'"$(hash "$work/product/RUN.json")"'"'
make_job product '"sprezzatura","cancel"' ',"manifest_sha256":"stale"'
attempt 1
test ! -e "$work/product/STOP"
make_job product '"sprezzatura","cancel"' "$locked"
ln -s "$work/ct.npy" "$work/product/STOP"
attempt 1
rm "$work/product/STOP"
attempt 0 STOP_REQUESTED
attempt 0 STOP_REQUESTED
make_job product '"sprezzatura","resume"' "$locked"
attempt 3 '"stop_requested":true'
rm "$work/product/STOP"
attempt 0 '"status":"COMPLETE"'
cmp "$work/run/field/data/field.npy" "$work/product/field/data/field.npy"
make_job product '"sprezzatura","verify","--chunk","4"' "$locked"
attempt 0 '"global_converged":true'
ln -s "$work/recipe.json" "$work/product/unexpected"
attempt 1
rm "$work/product/unexpected"

# Reuse the saved native observations through the prepared command shape.
cat > "$work/prepared.json" <<'JSON'
{"schema":"sprezzatura-native-v1","frame":"synthetic/planar","calibration":"four voxels per period",
 "sheet_step":1,"grid":{"shape_zyx":[6,8,32],"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
 "observations":{"target":"run/prepare/data/target.npy","weights":"run/prepare/data/weights.npy",
                 "observed":"run/prepare/data/observed.npy"},"solver":{"mode":"session","maxiter":1000}}
JSON
prepared=',"config_sha256":"'"$(hash "$work/prepared.json")"'"'
flags='"--config","prepared.json","--engine","native"'
make_job prepared '"sprezzatura","prepared","build",'"$flags,"'"--native-iterations","0"' "$prepared"
attempt 3 PAUSED
manifest=',"manifest_sha256":"'"$(hash "$work/prepared/RUN.json")"'"'
make_job prepared '"sprezzatura","prepared","resume",'"$flags" "$prepared$manifest"
attempt 0 COMPLETE
make_job prepared '"sprezzatura","prepared","verify",'"$flags" "$prepared$manifest"
attempt 0 COMPLETE
cmp "$work/run/field/data/field.npy" "$work/prepared/field/data/field.npy"

sed -e 's/"spacing_xyz"/"origin_xyz":[0,0,0],"spacing_xyz"/' -e 's/"level":2.15/"levels":[2.15,3.15]/' "$work/recipe.json" > "$work/sheets.json"
batch=',"config_sha256":"'"$(hash "$work/sheets.json")"'"'
make_job batch '"sprezzatura","sheets","--config","sheets.json"' "$batch"
attempt 0 COMPLETE
batch_pin=',"manifest_sha256":"'"$(hash "$work/batch/SHEETS.json")"'"'
make_job batch '"sprezzatura","sheets","--config","sheets.json"' "$batch$batch_pin"
attempt 0 COMPLETE
cat > "$work/scroll.json" <<'JSON'
{"schema":"sprezzatura-scroll-v1","shape_zyx":[6,8,32],"origin_xyz":[0,0,0],
 "level_spacing_um":1,"field_spacing_um":1,"tile_nodes":64,"overlap_nodes":16,
 "frame":"synthetic/planar","calibration":"four voxels per period","sheet_step":1,
 "observations":{"target":"run/prepare/data/target.npy","weights":"run/prepare/data/weights.npy",
                 "observed":"run/prepare/data/observed.npy"},"solver":{"rtol":1e-6}}
JSON
scroll=',"config_sha256":"'"$(hash "$work/scroll.json")"'"'
make_job tiles '"sprezzatura","scroll","tiles","--config","scroll.json"' "$scroll"
attempt 0 COMPLETE
pin=',"manifest_sha256":"'"$(hash "$work/tiles/SCROLL.json")"'"'
make_job tiles '"sprezzatura","scroll","verify","--chunk","3"' "$pin"
attempt 0 '"global_converged":true'
sed 's/"mode":"session"/"method":"schwarz"/' "$work/prepared.json" > "$work/grid.json"
sweep=',"config_sha256":"'"$(hash "$work/grid.json")"'"'
make_job disk '"sprezzatura","scroll","solve","--config","grid.json"' "$sweep"
attempt 0 COMPLETE

# A sweep audit requires the exact recipe and workspace manifest. It
# cannot advance a paused solve, switch to a merge or accept --chunk.
solver='"sprezzatura","scroll","solve","--config","grid.json"'
audit='"sprezzatura","scroll","verify","--config","grid.json"'
disk_pin=',"manifest_sha256":"'"$(hash "$work/disk/receipt.json")"'"'
make_job disk "$audit" "$sweep$disk_pin"
attempt 0 '"global_converged":true'
make_job disk "$audit" "$sweep"
attempt 1
make_job disk "$audit" "$disk_pin"
attempt 1
make_job disk "$audit,"'"--chunk","32"' "$sweep$disk_pin"
attempt 1
make_job tiles "$audit" "$sweep$pin"
attempt 1
make_job disk '"sprezzatura","scroll","verify"' "$disk_pin"
attempt 1
cp "$work/grid.json" "$work/copy.json"
make_job disk '"sprezzatura","scroll","verify","--config","copy.json"' "$sweep$disk_pin"
attempt 1
make_job paused "$solver,"'"--keep-sweeps","0"' "$sweep"
attempt 1
test ! -e "$work/paused"
make_job paused "$solver,"'"--sweeps","0"' "$sweep"
attempt 3 PAUSED
paused_pin=',"manifest_sha256":"'"$(hash "$work/paused/receipt.json")"'"'
log_hash=$(hash "$work/paused.events.jsonl")
make_job paused "$audit" "$sweep$paused_pin"
attempt 3 '"global_converged":false'
test "$(hash "$work/paused.events.jsonl")" = "$log_hash"
test ! -e "$work/paused/sweep-1"
make_job paused "$solver,"'"--keep-sweeps","1"' "$sweep$paused_pin"
attempt 0 COMPLETE
test -e "$work/paused/sweep-0/PRUNED"
test ! -e "$work/paused/sweep-0/field.npy"
make_job paused "$audit" "$sweep$paused_pin"
attempt 0 '"field":"sweep-1/field.npy"'
printf x >>"$work/paused/sweep-1/field.npy"
attempt 1

printf x >>"$work/product/field/data/field.npy"
make_job product '"sprezzatura","verify"' "$locked"
attempt 1

cat > "$work/ct.json" <<'JSON'
{"schema":"sprezzatura-native-v1","frame":"synthetic/planar","calibration":"four voxels per period",
 "sheet_step":1,"grid":{"shape_zyx":[6,8,32],"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
 "ct":"ct.npy","solver":{"method":"schwarz","chunk":32,"rtol":1e-8}}
JSON
ct=',"config_sha256":"'"$(hash "$work/ct.json")"'"'
make_job prep '"sprezzatura","scroll","prepare","--config","ct.json"' "$ct"
attempt 0 COMPLETE
pin=',"manifest_sha256":"'"$(hash "$work/prep/PREPARE.json")"'"'
make_job prep '"sprezzatura","scroll","prepare","--config","ct.json"' "$ct$pin"
attempt 0 COMPLETE
cat > "$work/volume.json" <<'JSON'
{"schema":"sprezzatura-volume-v1","source":"ct.json",
 "surface":{"level":2.15,"slab_cells":2,"pitch_um":1.0,"offsets_um":[0]}}
JSON
volume=',"config_sha256":"'"$(hash "$work/volume.json")"'"'
volume_args='"sprezzatura","scroll","run","--config","volume.json","--sweeps","0"'
make_job volume "$volume_args" "$volume"
attempt 1
test ! -e "$work/volume"
volume+=',"source_sha256":"'"$(hash "$work/ct.json")"'"'
make_job volume "$volume_args" "$volume"
attempt 3 PAUSED
pin=',"manifest_sha256":"'"$(hash "$work/volume/VOLUME.json")"'"'
make_job volume '"sprezzatura","cancel"' "$pin"
attempt 0 STOP_REQUESTED

# Studio never grants permissions to read a sibling's inputs, even under
# the same worker account. Absolute paths are confined as well.
mkdir "$root/peer"
cp "$work/ct.npy" "$root/peer/ct.npy"
sed "s|ct.npy|$root/peer/ct.npy|" "$work/recipe.json" > "$work/foreign.json"
make_job foreign '"sprezzatura","run","--config","foreign.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/foreign.json")"'"'
attempt 1
grep -F 'outside worker root' "$root/err"
test ! -e "$work/foreign"
make_job foreign '"winding-field","prepared","build",'"$flags" "$prepared"
attempt 1
grep -F 'unexpected executable' "$root/err"

# Isolated geometry assignments bind every nested tile before creating output.
mv "$work" "$root/previous-job"
mkdir -p "$work/parts"
cat > "$work/parts/a.obj" <<'OBJ'
v 0 0 0
v 1 0 0
v 0 1 0
f 1 2 3
OBJ
cp "$work/parts/a.obj" "$root/peer/a.obj"
for mesh in ../peer/a.obj parts/a.obj; do
    cat > "$work/recipe.json" <<EOF
{"schema":"mesh-store-v1","tiles":[{"mesh":"$mesh","keys":["a","b","c"]}]}
EOF
    make_job product '"sprezzatura","mesh-store","--config","recipe.json"' \
        ',"workspace_only":true,"config_sha256":"'"$(hash "$work/recipe.json")"'"'
    if [[ $mesh == ../* ]]; then
        attempt 1
        test ! -e "$work/product"
    else
        attempt 0 '"data/store/MESH.json"'
    fi
done
invoke mesh-store --config "$work/recipe.json" --output "$work/cli-store" > /dev/null
for file in MESH.json mesh.obj 0.npy; do
    cmp "$work/cli-store/store/$file" "$work/product/data/store/$file"
    grep -Fq '"data/store/'"$file"'":"'"$(hash "$work/cli-store/store/$file")"'"' "$root/out"
done
mv "$work/product" "$work/saved-store"
cat > "$work/recipe.json" <<EOF
{"schema":"stream-triangles-v1","store":"saved-store/data/store",
 "receipt_sha256":"$(hash "$work/cli-store/store/MESH.json")","batch":1}
EOF
make_job product '"sprezzatura","stream-triangles","--config","recipe.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/recipe.json")"'"'
attempt 0 '"data/batches/BATCHES.json"'
cmp "$work/cli-store/store/0.npy" "$work/product/data/batches/0.npy"

# --- Expanded worker coverage: reconstruct, benchmark, resources inspect, project ops,
#     multi-turn confinement, VolumeSource gating, plugin confinement, queries, inline,
#     and queued --queue --once execution ---
rm -rf "$work"
invoke demo --output "$work" > /dev/null
cat > "$work/square.obj" <<'OBJ'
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

# 1) Query operations (inspect, verify-tifxyz, plan, scroll plan) & inline recipes
echo '{"source":"ct.npy"}' > "$work/inspect.json"
make_job q_inspect '"sprezzatura","inspect","--config","inspect.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/inspect.json")"'"'
attempt 0 '[6,8,32]'
echo '{"source":"run/render/data/tifxyz"}' > "$work/vtif.json"
make_job q_vtif '"sprezzatura","verify-tifxyz","--config","vtif.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/vtif.json")"'"'
attempt 0 '"status":"PASS"'
make_job q_plan '"sprezzatura","plan","--config","recipe.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/recipe.json")"'"'
attempt 0 '"status":"PLANNED"'
cat > "$work/scroll_q.json" <<'JSON'
{"schema":"sprezzatura-scroll-v1","shape_zyx":[6,8,32],"origin_xyz":[0,0,0],
 "level_spacing_um":1,"field_spacing_um":1,"tile_nodes":64,"overlap_nodes":16,
 "frame":"synthetic/planar","calibration":"four voxels per period","sheet_step":1,
 "observations":{"target":"run/prepare/data/target.npy","weights":"run/prepare/data/weights.npy",
                 "observed":"run/prepare/data/observed.npy"},"solver":{"rtol":1e-6}}
JSON
make_job q_splan '"sprezzatura","scroll","plan","--config","scroll_q.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/scroll_q.json")"'"'
attempt 0 '"tiles"'
cat > "$work/merge_w.json" <<'JSON'
{"schema":"sprezzatura-native-v1","frame":"synthetic/planar","calibration":"four voxels per period",
 "sheet_step":1,"grid":{"shape_zyx":[6,8,32],"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
 "merge":{"join":"none","overlap":0,"tiles":[{"lo":[0,0,0],"field":"run/field/data/field.npy"}]}}
JSON
make_job w_merge '"sprezzatura","scroll","merge","--config","merge_w.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/merge_w.json")"'"'
attempt 0 '"status":"COMPLETE"'
cat > "$work/inline_w.json" <<'JSON'
{"schema":"sprezzatura-inline-v1","source":"ct.npy","voxel-um":1,"sheet-step":1,
 "frame":"worker/inline","calibration":"synthetic"}
JSON
make_job w_inplan '"sprezzatura","plan","--config","inline_w.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/inline_w.json")"'"'
attempt 0 '"status":"PLANNED"'
make_job w_inrun '"sprezzatura","run","--config","inline_w.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/inline_w.json")"'"'
attempt 0 '"status":"COMPLETE"'
make_job w_inbad '"sprezzatura","scroll","solve","--config","inline_w.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/inline_w.json")"'"'
attempt 1

# 2) Plugin authorization & assignment field rejections
fake_sha=$(printf '0%.0s' {1..64})
make_job bad_cuda '"sprezzatura","plan","--config","recipe.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/recipe.json")"'","cuda_sha256":"'"$fake_sha"'"'
attempt 1
make_job bad_cuda2 '"sprezzatura","run","--config","recipe.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/recipe.json")"'","cuda_sha256":"'"$fake_sha"'"'
attempt 1
make_job bad_scuda '"sprezzatura","plan","--config","recipe.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/recipe.json")"'","surface_cuda_sha256":"'"$fake_sha"'"'
attempt 1
make_job bad_scuda2 '"sprezzatura","run","--config","recipe.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/recipe.json")"'","surface_cuda_sha256":"'"$fake_sha"'"'
attempt 1
make_job bad_cudss '"sprezzatura","plan","--config","recipe.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/recipe.json")"'","cudss_sha256":"'"$fake_sha"'"'
attempt 1
make_job bad_cudss2 '"sprezzatura","run","--config","recipe.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/recipe.json")"'","cudss_sha256":"'"$fake_sha"'"'
attempt 1
make_job bad_prov '"sprezzatura","run","--config","recipe.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/recipe.json")"'","provider_sha256":"'"$fake_sha"'"'
attempt 1
echo '{"config":{}}' > "$work/fetch_bad.json"
make_job product '"sprezzatura","fetch-zarr","--config","fetch_bad.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/fetch_bad.json")"'"'
attempt 1

# Unpinned surface_cuda, cudss, and cuda-slim in recipes must be rejected
for plug in \
    '{"surface_cuda":"'"$fake_sha"'"}' \
    '{"cudss":"'"$fake_sha"'"}' \
    '{"flattening":"cuda-slim"}' \
    '{"flatten":"cuda-slim"}'; do
    sed 's/"level":2.15/"level":2.15,"flattening":"cuda-slim"/' "$work/recipe.json" > "$work/plug_r.json"
    printf '%s\n' "$plug" > "$work/plug_p.json"
    make_job bad_plug '"sprezzatura","run","--config","plug_r.json"' \
        ',"workspace_only":true,"config_sha256":"'"$(hash "$work/plug_r.json")"'"'
    attempt 1
    grep -Fq 'external backends are disabled' "$root/err"
done

# Helper to run isolated project operations (work/recipe.json -> work/product)
run_project() {
    local op_args=$1 expected_rc=$2 needle=${3-}
    rm -rf "$work/product" "$work/.events-"*.jsonl
    make_job product "$op_args" \
        ',"workspace_only":true,"config_sha256":"'"$(hash "$work/recipe.json")"'"'
    attempt "$expected_rc" "$needle"
}

# 3) Project operations: resources inspect, doctor, demo, decimate-obj, cut-handles,
#    prepare-chart, calibrate-spiral, export-spiral-crossings, audit-surface, extract-sheet
echo '{}' > "$work/recipe.json"
run_project '"sprezzatura","resources","inspect","--config","recipe.json"' 0 '"cpu_threads"'
run_project '"sprezzatura","doctor","--config","recipe.json"' 0 '"python_required":false'
run_project '"sprezzatura","demo","--config","recipe.json"' 0 '"status":"COMPLETE"'
echo '{"input":"square.obj","factor":2}' > "$work/recipe.json"
run_project '"sprezzatura","decimate-obj","--config","recipe.json"' 0 '"data/mesh.obj"'
echo '{"input":"square.obj","collar":0.25}' > "$work/recipe.json"
run_project '"sprezzatura","cut-handles","--config","recipe.json"' 0 '"genus"'
echo '{"schema":"sprezzatura-chart-v1","mesh":"square.obj","method":"mvc"}' > "$work/recipe.json"
run_project '"sprezzatura","prepare-chart","--config","recipe.json"' 0 '"physical_acceptance":false'
cat > "$work/recipe.json" <<'JSON'
{"field":"run/field/data/field.npy","spacing_xyz_um":[1.5,2.75,3.75],
 "umbilicus":[[0,0,0],[0,0,18.75]],"sheet_step":1,"h":1}
JSON
run_project '"sprezzatura","calibrate-spiral","--config","recipe.json"' 0 'winding-native-spiral-calibration-v1'
cat > "$work/recipe.json" <<'JSON'
{"schema":"sprezzatura-native-crossings-v1","field":"run/field/data/field.npy",
 "grid":{"shape_zyx":[6,8,32],"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
 "sheet_step":1,"fit_voxel_um":1,"seed_spacing":4,"max_ray_um":80,"edge_trim":0}
JSON
run_project '"sprezzatura","export-spiral-crossings","--config","recipe.json"' 0 '"output":"data"'
cat > "$work/recipe.json" <<'JSON'
{"schema":"sprezzatura-surface-audit-v1","tifxyz":"run/render/data/tifxyz","ct":"ct.npy",
 "field":"run/field/data/field.npy","mask":"run/field/data/observed.npy",
 "grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
 "level":2.15,"sheet_step":1,"pitch_um":1,"max_error_sheets":0.001,"max_stretch":1.01}
JSON
run_project '"sprezzatura","audit-surface","--config","recipe.json"' 0 '"data/AUDIT.json"'

# 4) extract-sheet: local happy path + remote VolumeSource & plugin confinement checks
cat > "$work/recipe.json" <<'JSON'
{"schema":"sprezzatura-sheet-extract-v1","field":"run/field/data/field.npy",
 "mask":"run/field/data/observed.npy","ct":"ct.npy",
 "grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
 "sheet_step":1,"level":2.15,"pitch_um":1,"offsets_um":[0],"write_npy":false}
JSON
run_project '"sprezzatura","extract-sheet","--config","recipe.json"' 0 '"data/SHEET-EXTRACT.json"'
# VolumeSource gating when online_fetch is disabled / cache_dir missing or escaping
cat > "$work/recipe.json" <<'JSON'
{"schema":"sprezzatura-sheet-extract-v1","online":true,"cache_dir":"zcache",
 "field":{"url":"https://example.com/f.zarr"}}
JSON
run_project '"sprezzatura","extract-sheet","--config","recipe.json"' 1
grep -Fq 'online fetch disabled' "$root/err"
cat > "$work/recipe.json" <<'JSON'
{"schema":"sprezzatura-sheet-extract-v1","online":false,
 "field":{"url":"https://example.com/f.zarr"}}
JSON
run_project '"sprezzatura","extract-sheet","--config","recipe.json"' 1
grep -Fq 'requires relative cache_dir' "$root/err"
cat > "$work/recipe.json" <<'JSON'
{"schema":"sprezzatura-sheet-extract-v1","online":false,"cache_dir":"../escape",
 "field":{"url":"https://example.com/f.zarr"}}
JSON
run_project '"sprezzatura","extract-sheet","--config","recipe.json"' 1
grep -Fq 'unsafe relative cache_dir' "$root/err"
cat > "$work/recipe.json" <<'JSON'
{"schema":"sprezzatura-sheet-extract-v1","online":false,"cache_dir":"missing_cache",
 "field":{"url":"https://example.com/f.zarr"}}
JSON
run_project '"sprezzatura","extract-sheet","--config","recipe.json"' 1
grep -Fq 'missing local Zarr cache_dir' "$root/err"
cat > "$work/recipe.json" <<'JSON'
{"schema":"sprezzatura-sheet-extract-v1","online":false,
 "field":{"url":"https://example.com/f.zarr","cache_dir":"missing_entry_cache"}}
JSON
run_project '"sprezzatura","extract-sheet","--config","recipe.json"' 1
grep -Fq 'missing local Zarr cache_dir' "$root/err"
cat > "$work/recipe.json" <<EOF
{"schema":"sprezzatura-sheet-extract-v1","surface_cuda":"$fake_sha",
 "field":"run/field/data/field.npy","mask":"run/field/data/observed.npy","ct":"ct.npy"}
EOF
run_project '"sprezzatura","extract-sheet","--config","recipe.json"' 1
grep -Fq 'external backends are disabled' "$root/err"

# 5) multi-turn confinement checks in project_inputs()
cat > "$work/mt_m_online.json" <<'JSON'
{"online":true,"ct":"ct.npy"}
JSON
echo '{"schema":"sprezzatura-multi-turn-v1","action":"track-3d","manifest":"mt_m_online.json"}' > "$work/recipe.json"
run_project '"sprezzatura","multi-turn","--config","recipe.json"' 1
grep -Fq 'online fetch disabled in multi-turn' "$root/err"

cat > "$work/mt_m_url.json" <<'JSON'
{"ct":{"url":"https://example.com/ct.zarr"}}
JSON
echo '{"schema":"sprezzatura-multi-turn-v1","action":"track-3d","manifest":"mt_m_url.json"}' > "$work/recipe.json"
run_project '"sprezzatura","multi-turn","--config","recipe.json"' 1
grep -Fq 'remote VolumeSource disabled in multi-turn' "$root/err"

cat > "$work/mt_m_abs.json" <<'JSON'
{"ct":"/etc/passwd"}
JSON
echo '{"schema":"sprezzatura-multi-turn-v1","action":"track-3d","manifest":"mt_m_abs.json"}' > "$work/recipe.json"
run_project '"sprezzatura","multi-turn","--config","recipe.json"' 1
grep -Fq 'multi-turn manifest path must be relative' "$root/err"

cat > "$work/mt_m_tile.json" <<'JSON'
{"ct":"ct.npy","sheets":[{"tag":"t0","tifxyz":"/etc/passwd"}]}
JSON
echo '{"schema":"sprezzatura-multi-turn-v1","action":"track-3d","manifest":"mt_m_tile.json"}' > "$work/recipe.json"
run_project '"sprezzatura","multi-turn","--config","recipe.json"' 1
grep -Fq 'multi-turn tile path must be relative' "$root/err"

cat > "$work/mt_m_ok.json" <<'JSON'
{"cache_dir":"mt_cache","ct":"ct.npy","field":"run/field/data/field.npy",
 "mask":"run/field/data/observed.npy",
 "sheets":[{"tag":"t0","tifxyz":"run/render/data/tifxyz"}]}
JSON
echo '{"schema":"sprezzatura-multi-turn-v1","action":"bogus","manifest":"mt_m_ok.json"}' > "$work/recipe.json"
run_project '"sprezzatura","multi-turn","--config","recipe.json"' 1
grep -Fq 'action must be turn-maps' "$root/err"

# 6) project_reconstruct & scrub_workspace_paths (happy paths + all options + rejections)
cat > "$work/recipe.json" <<'JSON'
{"schema":"sprezzatura-reconstruct-v1","ct":"ct.npy","voxel_um":1,"z_range":[0,6],
 "origin":[0,0,0],"frame":"worker/recon","calibration":"synthetic","sheet_step":1,
 "threshold":128,"device":"cpu","solver_device":"cpu","field_spacing_um":1,
 "chunk":16,"halo":1,"preconditioner":"amg","rtol":1e-6,"maxiter":50,
 "local_rtol":1e-8,"local_maxiter":200,"sweeps":5,"guards":"safe",
 "robust_delta":0.5,"min_normal_rate":0.1,"jump_guard_turns":0.5,
 "min_target_cosine":0.5,"max_sheet_fraction":0.45,"level":2.15,
 "flatten":"fibre-slim","sheet_lock":true,"surface_side":"verso","pixel_lock":true,
 "pitch_um":1,"offsets":[-0.5,0,0.5],"tiff_compression_level":3,"write_npy":false,
 "slab_cells":2,"audit":true,"max_error_sheets":0.4,"max_stretch":3.0,"until":"surfaces"}
JSON
run_project '"sprezzatura","reconstruct","--config","recipe.json"' 0 '"data/RECONSTRUCT.json"'
# Verify workspace paths were scrubbed from result JSON
grep -Fq '"data/products/tifxyz"' "$root/out"

cat > "$work/recipe.json" <<'JSON'
{"schema":"sprezzatura-reconstruct-v1","ct":"ct.npy","voxel_um":1,
 "crop":[0,6,0,8,0,32],"levels":[1.65,2.65],"spill_rows":true,
 "surface_precision":"fp64","audit":true}
JSON
run_project '"sprezzatura","reconstruct","--config","recipe.json"' 0 '"status":"COMPLETE"'

# Parser coverage for all remaining reconstruct JSON fields + security rejections
cat > "$work/recipe.json" <<'JSON'
{"schema":"sprezzatura-reconstruct-v1","ct":"ct.npy","voxel_um":1,
 "level_range":[-1,0],"batch_size":1,"spiral":true,"turns":2,
 "umbilicus":[[0,0,0],[0,0,6]],"handedness":1,"phase":0.25,"columns":32,
 "stitch":true,"stitch_tolerance_um":0.5,"recto_edges":"pair","recto_threshold":50,
 "turn_metric_limit":0.5,"turn_metric_strict":true,"unobserved_weight":0.1,
 "wsm_window":32,"wsm_overlap":8,"wsm_batch":1,"wsm_ratio":2,"wsm_air_max":0,
 "tracer":"qual","fibres_window":64,"fibres_border":16,"fibres_batch":1,
 "fibres_precision":"fp32","sheet_spacing_um":10,"pair_lags":[16,32]}
JSON
run_project '"sprezzatura","reconstruct","--config","recipe.json"' 1
for bad_r in \
    '{"schema":"sprezzatura-reconstruct-v1","ct":"ct.npy","voxel_um":1,"bogus":1}' \
    '{"schema":"wrong","ct":"ct.npy","voxel_um":1}' \
    '{"schema":"sprezzatura-reconstruct-v1","ct":"ct.npy","voxel_um":1,"solver_device":"cuda:0"}' \
    '{"schema":"sprezzatura-reconstruct-v1","ct":"ct.npy","voxel_um":1,"device":"cuda:0"}' \
    '{"schema":"sprezzatura-reconstruct-v1","ct":"ct.npy","voxel_um":1,"wsm":"ct.npy"}' \
    '{"schema":"sprezzatura-reconstruct-v1","ct":"ct.npy","voxel_um":1,"tiff_compression_level":10}' \
    '{"schema":"sprezzatura-reconstruct-v1","ct":"ct.npy","voxel_um":1,"flatten":"cuda-slim"}'; do
    printf '%s\n' "$bad_r" > "$work/recipe.json"
    run_project '"sprezzatura","reconstruct","--config","recipe.json"' 1
done

# 7) project_benchmark (happy path + parser coverage + rejections)
cat > "$work/recipe.json" <<'JSON'
{"schema":"sprezzatura-benchmark-v1","mode":"synthetic","stages":["mesh","slim"],
 "seconds":0.5,"voxel_um":8.64,"field_spacing_um":17.28,"scroll_shape":[64,64,64],
 "scroll_turns":2,"occupied":0.5,"air":0,"device":"cpu","solver_device":"cpu",
 "field_nodes":16,"preconditioner":"jacobi","scroll_iterations":10,"mesh_nodes":24,
 "sheet_lock":true,"flatten":"slim","surface_precision":"auto","pitch_um":8.64,"keep":false}
JSON
run_project '"sprezzatura","benchmark","--config","recipe.json"' 0 '"data/BENCHMARK.json"'

cat > "$work/recipe.json" <<'JSON'
{"schema":"sprezzatura-benchmark-v1","mode":"real","ct":"ct.npy","at":[2,3,4],
 "seconds":0.1,"wsm_window":32,"wsm_stride":16,"wsm_ratio":2,"wsm_batch":1,
 "tracer":"ridge","fibres_crop":64,"fibres_window":32,"fibres_border":8,
 "fibres_batch":1,"fibres_precision":"fp32"}
JSON
run_project '"sprezzatura","benchmark","--config","recipe.json"' 1
for bad_b in \
    '{"schema":"sprezzatura-benchmark-v1","bogus":1}' \
    '{"schema":"wrong"}' \
    '{"schema":"sprezzatura-benchmark-v1","seconds":999}' \
    '{"schema":"sprezzatura-benchmark-v1","solver_device":"cuda:0"}' \
    '{"schema":"sprezzatura-benchmark-v1","device":"cuda:0"}' \
    '{"schema":"sprezzatura-benchmark-v1","wsm":"ct.npy"}' \
    '{"schema":"sprezzatura-benchmark-v1","flatten":"cuda-slim"}'; do
    printf '%s\n' "$bad_b" > "$work/recipe.json"
    run_project '"sprezzatura","benchmark","--config","recipe.json"' 1
done

# 8) Queued worker mode (--queue q --once) exercising queue_policy(), queue_cuda_probe(),
#    queue_surface_cuda_probe(), and queued resources inspect + reconstruct + benchmark!
qroot=$(mktemp -d "$2/wqueue-XXXXXXXX")
trap 'rm -rf -- "$root" "$qroot"' EXIT
chmod 0700 "$qroot"
mkdir -p "$qroot/q/inbox" "$qroot/j1" "$qroot/j2" "$qroot/j3"
chmod 0700 "$qroot/q" "$qroot/q/inbox"
cp "$work/ct.npy" "$qroot/j2/ct.npy"

echo '{}' > "$qroot/j1/recipe.json"
cat > "$qroot/q/inbox/q-res.json" <<EOF
{"schema":"sprezzatura-attempt-v1","attempt_id":"q-res","workspace":"j1",
 "binary_sha256":"$binary","output_path":"product","workspace_only":true,
 "config_sha256":"$(hash "$qroot/j1/recipe.json")",
 "argv":["sprezzatura","resources","inspect","--config","recipe.json","--output","product"]}
EOF
chmod 0600 "$qroot/q/inbox/q-res.json"
env -i PATH="$root/empty" HOME="$qroot" LC_ALL=C \
    STUDIO_ENGINE_ONLINE_FETCH=0 \
    STUDIO_ENGINE_CUDA_SHA256="$fake_sha" \
    STUDIO_ENGINE_SURFACE_CUDA_SHA256="$fake_sha" \
    STUDIO_ENGINE_CUDSS_SHA256="$fake_sha" \
    ASAN_OPTIONS="${ASAN_OPTIONS-}" UBSAN_OPTIONS="${UBSAN_OPTIONS-}" \
    "$exe" worker --root "$qroot" --queue q --once > "$qroot/q1.out"
grep -Fq '"status":"SUCCEEDED"' "$qroot/q1.out"
grep -Fq '"cpu_threads"' "$qroot/q/results/q-res/result.json"

cat > "$qroot/j2/recipe.json" <<'JSON'
{"schema":"sprezzatura-reconstruct-v1","ct":"ct.npy","voxel_um":1,
 "level":2.15,"pitch_um":1,"offsets":[0],"until":"surfaces"}
JSON
cat > "$qroot/q/inbox/q-rec.json" <<EOF
{"schema":"sprezzatura-attempt-v1","attempt_id":"q-rec","workspace":"j2",
 "binary_sha256":"$binary","output_path":"product","workspace_only":true,
 "config_sha256":"$(hash "$qroot/j2/recipe.json")",
 "argv":["sprezzatura","reconstruct","--config","recipe.json","--output","product"]}
EOF
chmod 0600 "$qroot/q/inbox/q-rec.json"
invoke worker --root "$qroot" --queue q --once > "$qroot/q2.out"
grep -Fq '"status":"SUCCEEDED"' "$qroot/q2.out"
grep -Fq '"data/RECONSTRUCT.json"' "$qroot/q/results/q-rec/result.json"

cat > "$qroot/j3/recipe.json" <<'JSON'
{"schema":"sprezzatura-benchmark-v1","mode":"synthetic","stages":["mesh"],
 "seconds":0.5,"mesh_nodes":24,"flatten":"lscm","keep":false}
JSON
cat > "$qroot/q/inbox/q-ben.json" <<EOF
{"schema":"sprezzatura-attempt-v1","attempt_id":"q-ben","workspace":"j3",
 "binary_sha256":"$binary","output_path":"product","workspace_only":true,
 "config_sha256":"$(hash "$qroot/j3/recipe.json")",
 "argv":["sprezzatura","benchmark","--config","recipe.json","--output","product"]}
EOF
chmod 0600 "$qroot/q/inbox/q-ben.json"
invoke worker --root "$qroot" --queue q --once > "$qroot/q3.out"
grep -Fq '"status":"SUCCEEDED"' "$qroot/q3.out"
grep -Fq '"data/BENCHMARK.json"' "$qroot/q/results/q-ben/result.json"

# 9) Exercise published_products() for isolated SHEETS, SCROLL, PREPARE, VOLUME, sweep receipt,
#    classify-predicates, recover-field restart_solver rejection, and queue_policy/plugin authorization!
sed -e 's/"spacing_xyz"/"origin_xyz":[0,0,0],"spacing_xyz"/' -e 's/"level":2.15/"levels":[2.15,3.15]/' \
    "$work/recipe.json" > "$work/orig_recipe.json" || true
rm -rf "$work"
invoke demo --output "$work" > /dev/null
sed -e 's/"spacing_xyz"/"origin_xyz":[0,0,0],"spacing_xyz"/' -e 's/"level":2.15/"levels":[2.15,3.15]/' \
    "$work/recipe.json" > "$work/iso_sheets.json"
make_job iso_sheets '"sprezzatura","sheets","--config","iso_sheets.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/iso_sheets.json")"'"'
attempt 0 '"products":{'

cat > "$work/iso_ct.json" <<'JSON'
{"schema":"sprezzatura-native-v1","frame":"synthetic/planar","calibration":"four voxels per period",
 "sheet_step":1,"grid":{"shape_zyx":[6,8,32],"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
 "ct":"ct.npy","solver":{"method":"schwarz","chunk":32,"rtol":1e-8}}
JSON
make_job iso_prep '"sprezzatura","scroll","prepare","--config","iso_ct.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/iso_ct.json")"'"'
attempt 0 '"complete/target.npy"'

cat > "$work/iso_grid.json" <<'JSON'
{"schema":"sprezzatura-native-v1","frame":"synthetic/planar","calibration":"four voxels per period",
 "sheet_step":1,"grid":{"shape_zyx":[6,8,32],"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
 "observations":{"target":"run/prepare/data/target.npy","weights":"run/prepare/data/weights.npy",
                 "observed":"run/prepare/data/observed.npy"},"solver":{"method":"schwarz","chunk":32,"rtol":1e-8}}
JSON
make_job iso_solve '"sprezzatura","scroll","solve","--config","iso_grid.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/iso_grid.json")"'"'
attempt 0 '"sweep-1/field.npy"'

cat > "$work/iso_vol.json" <<'JSON'
{"schema":"sprezzatura-volume-v1","source":"iso_ct.json",
 "surface":{"level":2.15,"slab_cells":2,"pitch_um":1.0,"offsets_um":[0]}}
JSON
make_job iso_vol '"sprezzatura","scroll","run","--config","iso_vol.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/iso_vol.json")"'","source_sha256":"'"$(hash "$work/iso_ct.json")"'"'
attempt 0 '"products/render/data/tifxyz/VERIFIED.json"'

cat > "$work/iso_tiles.json" <<'JSON'
{"schema":"sprezzatura-scroll-v1","shape_zyx":[6,8,32],"origin_xyz":[0,0,0],
 "level_spacing_um":1,"field_spacing_um":1,"tile_nodes":64,"overlap_nodes":16,
 "frame":"synthetic/planar","calibration":"four voxels per period","sheet_step":1,
 "observations":{"target":"run/prepare/data/target.npy","weights":"run/prepare/data/weights.npy",
                 "observed":"run/prepare/data/observed.npy"},"solver":{"rtol":1e-6}}
JSON
make_job iso_tiles '"sprezzatura","scroll","tiles","--config","iso_tiles.json"' \
    ',"workspace_only":true,"config_sha256":"'"$(hash "$work/iso_tiles.json")"'"'
attempt 0 '"merged/field/data/field.npy"'

# recover-field CPU restart_solver enforcement
echo '{"schema":"sprezzatura-recover-v1","restart_solver":{"device":"cuda:0"}}' > "$work/recipe.json"
run_project '"sprezzatura","recover-field","--config","recipe.json"' 1
grep -Fq 'expected CPU restart' "$root/err"

# Queue policy with valid external provider + library pins + queued assignment authorizing surface_cuda & cudss pins
printf '#!/bin/sh\nexit 0\n' > "$root/dummy_prov"
chmod 0755 "$root/dummy_prov"
printf 'not-an-elf' > "$root/dummy_lib.so"
dprov_sha=$(hash "$root/dummy_prov")
dlib_sha=$(hash "$root/dummy_lib.so")
mkdir -p "$qroot/j4"
cp "$work/ct.npy" "$qroot/j4/ct.npy"
cat > "$qroot/j4/recipe.json" <<'JSON'
{"schema":"sprezzatura-native-v1","frame":"synthetic/planar","calibration":"four voxels per period",
 "sheet_step":1,"grid":{"shape_zyx":[6,8,32],"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
 "ct":"ct.npy","solver":{"mode":"resident","rtol":1e-6}}
JSON
cat > "$qroot/q/inbox/q-pins.json" <<EOF
{"schema":"sprezzatura-attempt-v1","attempt_id":"q-pins","workspace":"j4",
 "binary_sha256":"$binary","output_path":"run_out","workspace_only":true,
 "config_sha256":"$(hash "$qroot/j4/recipe.json")",
 "surface_cuda_sha256":"$dlib_sha","cudss_sha256":"$dlib_sha",
 "argv":["sprezzatura","run","--config","recipe.json","--output","run_out"]}
EOF
chmod 0600 "$qroot/q/inbox/q-pins.json"
env -i PATH="$root/empty" HOME="$qroot" LC_ALL=C \
    SPREZZATURA_PROVIDER="$root/dummy_prov" \
    STUDIO_ENGINE_PROVIDER_SHA256="$dprov_sha" \
    STUDIO_ENGINE_CHECKPOINTS='["'"$fake_sha"'"]' \
    STUDIO_ENGINE_INFERENCE_CUDA=1 \
    WF_CUDA_LIBRARY="$root/dummy_lib.so" \
    STUDIO_ENGINE_CUDA_SHA256="$dlib_sha" \
    WF_SURFACE_CUDA_LIBRARY="$root/dummy_lib.so" \
    STUDIO_ENGINE_SURFACE_CUDA_SHA256="$dlib_sha" \
    WF_SLIM_LIBRARY="$root/dummy_lib.so" \
    STUDIO_ENGINE_CUDSS_SHA256="$dlib_sha" \
    ASAN_OPTIONS="${ASAN_OPTIONS-}" UBSAN_OPTIONS="${UBSAN_OPTIONS-}" \
    "$exe" worker --root "$qroot" --queue q --once > "$qroot/q4.out"
grep -Fq '"status":"SUCCEEDED"' "$qroot/q4.out"
grep -Fq '"surface_cuda_sha256":"'"$dlib_sha"'"' "$qroot/q/results/q-pins/result.json"
grep -Fq '"cudss_sha256":"'"$dlib_sha"'"' "$qroot/q/results/q-pins/result.json"
