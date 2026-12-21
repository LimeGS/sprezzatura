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
