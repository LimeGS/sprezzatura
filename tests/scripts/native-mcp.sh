#!/usr/bin/env bash
set -euo pipefail

binary=${1:?expected path to sprezzatura}
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
parent=$(cd "$temp" && pwd -P)
root=$parent/work
"$binary" demo --output "$root" > /dev/null
ln -s "$root" "$parent/link"
ln -s "$root/recipe.json" "$root/link.json"
ln -s "$parent" "$root/out"
cp "$root/recipe.json" "$parent/outside.json"
if "$binary" mcp --root "$parent/link" < /dev/null > /dev/null 2>&1; then
    echo "MCP followed symlink root" >&2
    exit 1
fi

initialize='{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","clientInfo":{"name":"test","version":"1"},"capabilities":{}}}'
initialized='{"jsonrpc":"2.0","method":"notifications/initialized"}'
"$binary" mcp --root "$root" > "$parent/answers" <<EOF
{"jsonrpc":"2.0","id":0,"method":"tools/list"}
$initialize
$initialized
{"jsonrpc":"2.0","id":"test","method":"ping"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"doctor"}}
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"plan","arguments":{"config":"recipe.json"}}}
{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"run","arguments":{"config":"recipe.json","output":"second","until":"prepare"}}}
{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"status","arguments":{"output":"second"}}}
{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"resume","arguments":{"output":"second","iterations":1000}}}
{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"verify","arguments":{"output":"second","chunk":3}}}
EOF
check() {
    if [[ "$1" != *"$2"* ]]; then
        printf 'Expected %s, got %s\n' "$2" "$1" >&2
        exit 1
    fi
}
read_answers() {
    answers=()
    while IFS= read -r response; do answers+=("$response"); done < "$parent/answers"
}
read_answers
[[ ${#answers[@]} == 10 ]]
check "${answers[0]}" '"code":-32600'
check "${answers[1]}" '"protocolVersion":"2025-06-18"'
check "${answers[2]}" '"id":"test"'
for tool in plan run resume verify status doctor resources-inspect logs monitor report extract-sheet multi-turn reconstruct benchmark; do
    check "${answers[3]}" "\"name\":\"$tool\""
done
check "${answers[4]}" 'C++20'
check "${answers[5]}" PLANNED
check "${answers[6]}" PAUSED
check "${answers[7]}" PAUSED
check "${answers[8]}" COMPLETE
check "${answers[9]}" COMPLETE
check "${answers[9]}" global_converged
[[ -d "$root/second/render/data/tifxyz" ]]

mkdir "$root/bad"
printf '{"base":"%s","recipe":{}}\n' "$parent" > "$root/bad/RUN.json"
printf '{"merge":{"tiles":[{"field":{"path":"%s"}}]}}\n' "$parent/outside.json" > "$root/escape.json"
printf '{"ct":"out/outside.json"}\n' > "$root/symlink.json"
printf '{"solver":{"device":"cuda:0"}}\n' > "$root/gpu.json"
"$binary" mcp --root "$root" > "$parent/answers" <<EOF
$initialize
$initialized
invalid
{"jsonrpc":"2.0","id":1,"id":2,"method":"ping"}
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"fetch-zarr"}}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"plan","arguments":{"config":"../outside.json"}}}
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"plan","arguments":{"config":"link.json"}}}
{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"plan","arguments":{"config":"escape.json"}}}
{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"plan","arguments":{"config":"symlink.json"}}}
{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"plan","arguments":{"config":"gpu.json"}}}
{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"run","arguments":{"config":"recipe.json","output":"out/sibling"}}}
{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"resume","arguments":{"output":"bad"}}}
{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"status","arguments":{"output":"second","iterations":0}}}
{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"run","arguments":{"config":"recipe.json","output":"$parent/sibling"}}}
{"jsonrpc":"2.0","method":"tools/call","params":{"name":"run","arguments":{"config":"recipe.json","output":"notification"}}}
{"jsonrpc":"2.0","id":12,"method":"ping"}
EOF
read_answers
[[ ${#answers[@]} == 14 && ! -e "$root/notification" && ! -e "$parent/sibling" ]]
check "${answers[1]}" '-32700'
check "${answers[2]}" '-32700'
check "${answers[3]}" '-32602'
for i in {4..12}; do check "${answers[i]}" '"isError":true'; done
check "${answers[6]}" 'path outside MCP root'
check "${answers[7]}" 'symlink'
check "${answers[8]}" 'requires CPU'
check "${answers[10]}" 'path outside MCP root'
check "${answers[13]}" '"result":{}'

# Validate a nested pair descriptor before parsing or hashing the recipe.
printf '{"fibres":{"fibre_pairs":{"path":"%s"}}}\n' "$parent/outside.json" > "$root/pairs.json"
"$binary" mcp --root "$root" > "$parent/answers" <<EOF
$initialize
$initialized
{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"plan","arguments":{"config":"pairs.json"}}}
EOF
read_answers
check "${answers[1]}" 'path outside MCP root'

# Verify newly exposed local offline MCP tools and tightened surface_cuda/online preflight.
printf '{"schema":"sprezzatura-sheet-extract-v1","surface_cuda":"/tmp/evil.so"}\n' > "$root/surf_cuda.json"
printf '{"schema":"sprezzatura-sheet-extract-v1","online":true}\n' > "$root/online_es.json"
"$binary" mcp --root "$root" > "$parent/answers" <<EOF
$initialize
$initialized
{"jsonrpc":"2.0","id":14,"method":"tools/call","params":{"name":"resources-inspect"}}
{"jsonrpc":"2.0","id":15,"method":"tools/call","params":{"name":"hash","arguments":{"source":"ct.npy"}}}
{"jsonrpc":"2.0","id":16,"method":"tools/call","params":{"name":"extract-sheet","arguments":{"config":"surf_cuda.json","output":"es_gpu"}}}
{"jsonrpc":"2.0","id":17,"method":"tools/call","params":{"name":"extract-sheet","arguments":{"config":"online_es.json","output":"es_online"}}}
EOF
read_answers
[[ ${#answers[@]} == 5 ]]
check "${answers[1]}" '"isError":false'
check "${answers[1]}" 'threads'
check "${answers[2]}" '"isError":false'
check "${answers[2]}" 'sha256'
check "${answers[3]}" '"isError":true'
check "${answers[3]}" 'CUDA'
check "${answers[4]}" '"isError":true'
check "${answers[4]}" 'offline'

# An oversized message is discarded exactly once and the next request works.
{
    printf '%1048577s\n' x
    printf '%s\n' '{"jsonrpc":"2.0","id":5,"method":"ping"}'
} | "$binary" mcp --root "$root" > "$parent/answers"
read_answers
[[ ${#answers[@]} == 2 ]]
check "${answers[0]}" 'Message too large'
check "${answers[1]}" '"id":5'

# Generate a logged workflow run for logs/monitor/report tools, plus configs for all local MCP tool kinds.
"$binary" run --config "$root/recipe.json" --output "$root/logged" > /dev/null
cat > "$root/square.obj" <<'OBJ'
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
cat > "$root/ct_schwarz.json" <<'JSON'
{"schema":"sprezzatura-native-v1","frame":"synthetic/planar","calibration":"four voxels per period",
 "sheet_step":1,"grid":{"shape_zyx":[6,8,32],"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
 "ct":"ct.npy","solver":{"method":"schwarz","chunk":32,"rtol":1e-8}}
JSON
cat > "$root/vol_mcp.json" <<'JSON'
{"schema":"sprezzatura-volume-v1","source":"ct_schwarz.json",
 "surface":{"level":2.15,"slab_cells":2,"pitch_um":1.0,"offsets_um":[0]}}
JSON
cat > "$root/scroll_tiles_mcp.json" <<'JSON'
{"schema":"sprezzatura-scroll-v1","shape_zyx":[6,8,32],"origin_xyz":[0,0,0],
 "level_spacing_um":1,"field_spacing_um":1,"tile_nodes":64,"overlap_nodes":16,
 "frame":"synthetic/planar","calibration":"four voxels per period","sheet_step":1,
 "observations":{"target":"run/prepare/data/target.npy","weights":"run/prepare/data/weights.npy",
                 "observed":"run/prepare/data/observed.npy"},"solver":{"mode":"session","maxiter":1000}}
JSON
cat > "$root/merge_mcp.json" <<'JSON'
{"schema":"sprezzatura-native-v1","frame":"synthetic/planar","calibration":"four voxels per period",
 "sheet_step":1,"grid":{"shape_zyx":[6,8,32],"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
 "merge":{"join":"none","overlap":0,"tiles":[{"lo":[0,0,0],"field":"run/field/data/field.npy"}]}}
JSON
cat > "$root/prepared_mcp.json" <<'JSON'
{"schema":"sprezzatura-native-v1","frame":"synthetic/planar","calibration":"four voxels per period",
 "sheet_step":1,"grid":{"shape_zyx":[6,8,32],"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
 "observations":{"target":"run/prepare/data/target.npy","weights":"run/prepare/data/weights.npy",
                 "observed":"run/prepare/data/observed.npy"},"solver":{"mode":"session","maxiter":1000}}
JSON
sed 's/"mode":"session"/"method":"schwarz"/' "$root/prepared_mcp.json" > "$root/grid_schwarz_mcp.json"
sed -e 's/"spacing_xyz"/"origin_xyz":[0,0,0],"spacing_xyz"/' -e 's/"level":2.15/"levels":[2.15,3.15]/' \
    "$root/recipe.json" > "$root/sheets_mcp.json"
cat > "$root/orient_mcp.json" <<'JSON'
{"schema":"grid-orientation-v1","grid":"ct.npy","spiral_outward_sense":"CW",
 "z_direction_is_top_to_bottom":false,"column_ranges":[[0,2],[2,8]]}
JSON
cat > "$root/mesh_store_mcp.json" <<'JSON'
{"schema":"mesh-store-v1","tiles":[{"mesh":"square.obj","keys":["a","b","c","d","e"]}]}
JSON
cat > "$root/chart_mcp.json" <<'JSON'
{"schema":"sprezzatura-chart-v1","mesh":"square.obj","method":"mvc"}
JSON
cat > "$root/audit_mcp.json" <<'JSON'
{"schema":"sprezzatura-surface-audit-v1","tifxyz":"run/render/data/tifxyz","ct":"ct.npy",
 "field":"run/field/data/field.npy","mask":"run/field/data/observed.npy",
 "grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
 "level":2.15,"sheet_step":1,"pitch_um":1,"max_error_sheets":0.001,"max_stretch":1.01}
JSON
cat > "$root/cal_mcp.json" <<'JSON'
{"field":"run/field/data/field.npy","spacing_xyz_um":[1.5,2.75,3.75],
 "umbilicus":[[0,0,0],[0,0,18.75]],"sheet_step":1,"h":1}
JSON
cat > "$root/cross_mcp.json" <<'JSON'
{"schema":"sprezzatura-native-crossings-v1","field":"run/field/data/field.npy",
 "grid":{"shape_zyx":[6,8,32],"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
 "sheet_step":1,"fit_voxel_um":1,"seed_spacing":4,"max_ray_um":80,"edge_trim":0}
JSON
cat > "$root/extract_mcp.json" <<'JSON'
{"schema":"sprezzatura-sheet-extract-v1","online":false,"cache_dir":"local_cache",
 "field":"run/field/data/field.npy","mask":"run/field/data/observed.npy","ct":"ct.npy",
 "grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
 "sheet_step":1,"level":2.15,"pitch_um":1,"offsets_um":[0],"write_npy":false}
JSON
cat > "$root/mt_bad_mcp.json" <<'JSON'
{"schema":"sprezzatura-multi-turn-v1","action":"bogus","manifest":"recipe.json"}
JSON
cat > "$root/recover_bad_mcp.json" <<'JSON'
{"schema":"invalid-recover-v1","source":"ct.npy"}
JSON
cat > "$root/consensus_bad_mcp.json" <<'JSON'
{"field":"run/field/data/field.npy","constraints":"ct.npy"}
JSON
mkdir "$root/pyr_empty"

# Exercise every remaining ToolKind in mcp.cpp (observability, source_inspect, demo, scroll,
# sheets, prepared, reconstruct, benchmark, decimate-obj, cut-handles, build-pyramid,
# recover-field, consensus, geometry, project_config).
"$binary" mcp --root "$root" > "$parent/answers" <<EOF
{"jsonrpc":"2.0","id":100,"method":"initialize","params":{"protocolVersion":"1999-01-01","clientInfo":{"name":"t","version":"1"},"capabilities":{}}}
$initialized
{"jsonrpc":"2.0","id":101,"method":"tools/call","params":{"name":"inspect","arguments":{"source":"ct.npy"}}}
{"jsonrpc":"2.0","id":102,"method":"tools/call","params":{"name":"verify-tifxyz","arguments":{"source":"run/render/data/tifxyz"}}}
{"jsonrpc":"2.0","id":103,"method":"tools/call","params":{"name":"logs","arguments":{"output":"logged","level":"DEBUG","attempt":"all","stage":"prepare","component":"pipeline.prepare","json":true,"heartbeats":true}}}
{"jsonrpc":"2.0","id":104,"method":"tools/call","params":{"name":"logs","arguments":{"log":"logged.events.jsonl","attempt":"1"}}}
{"jsonrpc":"2.0","id":105,"method":"tools/call","params":{"name":"logs","arguments":{"output":"logged","log":"logged.events.jsonl"}}}
{"jsonrpc":"2.0","id":106,"method":"tools/call","params":{"name":"monitor","arguments":{"output":"logged"}}}
{"jsonrpc":"2.0","id":107,"method":"tools/call","params":{"name":"report","arguments":{"log":"logged.events.jsonl"}}}
{"jsonrpc":"2.0","id":108,"method":"tools/call","params":{"name":"demo","arguments":{"output":"mcp_demo"}}}
{"jsonrpc":"2.0","id":109,"method":"tools/call","params":{"name":"scroll-plan","arguments":{"config":"scroll_tiles_mcp.json"}}}
{"jsonrpc":"2.0","id":110,"method":"tools/call","params":{"name":"scroll-prepare","arguments":{"config":"ct_schwarz.json","output":"mcp_sprep"}}}
{"jsonrpc":"2.0","id":111,"method":"tools/call","params":{"name":"scroll-solve","arguments":{"config":"grid_schwarz_mcp.json","output":"mcp_ssolve","sweeps":1,"keep_sweeps":1}}}
{"jsonrpc":"2.0","id":112,"method":"tools/call","params":{"name":"scroll-verify","arguments":{"output":"mcp_ssolve","config":"grid_schwarz_mcp.json"}}}
{"jsonrpc":"2.0","id":113,"method":"tools/call","params":{"name":"scroll-run","arguments":{"config":"vol_mcp.json","output":"mcp_srun","sweeps":2,"keep_sweeps":1}}}
{"jsonrpc":"2.0","id":114,"method":"tools/call","params":{"name":"scroll-tiles","arguments":{"config":"scroll_tiles_mcp.json","output":"mcp_stiles","iterations":500}}}
{"jsonrpc":"2.0","id":115,"method":"tools/call","params":{"name":"scroll-verify","arguments":{"output":"mcp_stiles","chunk":3}}}
{"jsonrpc":"2.0","id":116,"method":"tools/call","params":{"name":"scroll-merge","arguments":{"config":"merge_mcp.json","output":"mcp_smerge"}}}
{"jsonrpc":"2.0","id":117,"method":"tools/call","params":{"name":"sheets","arguments":{"config":"sheets_mcp.json","output":"mcp_sheets"}}}
{"jsonrpc":"2.0","id":118,"method":"tools/call","params":{"name":"prepared-build","arguments":{"config":"prepared_mcp.json","output":"mcp_pbuild","iterations":0}}}
{"jsonrpc":"2.0","id":119,"method":"tools/call","params":{"name":"prepared-resume","arguments":{"output":"mcp_pbuild","until":"field","iterations":1000}}}
{"jsonrpc":"2.0","id":120,"method":"tools/call","params":{"name":"prepared-verify","arguments":{"output":"mcp_pbuild","chunk":3}}}
{"jsonrpc":"2.0","id":121,"method":"tools/call","params":{"name":"reconstruct","arguments":{"ct":"ct.npy","voxel_um":1,"output":"mcp_recon","guards":"safe","flatten":"fibre-slim","sheet_lock":true,"spiral":false,"audit":false,"level":2.15,"pitch_um":1,"tiff_compression_level":3,"write_npy":false,"until":"surfaces"}}}
{"jsonrpc":"2.0","id":122,"method":"tools/call","params":{"name":"benchmark","arguments":{"output":"mcp_bench","mode":"synthetic","seconds":0.5,"mesh_nodes":24,"sheet_lock":true,"keep":false}}}
{"jsonrpc":"2.0","id":123,"method":"tools/call","params":{"name":"decimate-obj","arguments":{"input":"square.obj","factor":2,"output":"mcp_dec"}}}
{"jsonrpc":"2.0","id":124,"method":"tools/call","params":{"name":"cut-handles","arguments":{"input":"square.obj","output":"mcp_cut","collar":0.25}}}
{"jsonrpc":"2.0","id":125,"method":"tools/call","params":{"name":"build-pyramid","arguments":{"component":"pyr_empty","output":"mcp_pyr"}}}
{"jsonrpc":"2.0","id":126,"method":"tools/call","params":{"name":"recover-field","arguments":{"config":"recover_bad_mcp.json","output":"mcp_rec"}}}
{"jsonrpc":"2.0","id":127,"method":"tools/call","params":{"name":"consensus","arguments":{"config":"consensus_bad_mcp.json","output":"mcp_cons"}}}
{"jsonrpc":"2.0","id":128,"method":"tools/call","params":{"name":"orient-grid","arguments":{"config":"orient_mcp.json","output":"mcp_orient"}}}
{"jsonrpc":"2.0","id":129,"method":"tools/call","params":{"name":"mesh-store","arguments":{"config":"mesh_store_mcp.json","output":"mcp_mstore"}}}
{"jsonrpc":"2.0","id":130,"method":"tools/call","params":{"name":"prepare-chart","arguments":{"config":"chart_mcp.json","output":"mcp_chart"}}}
{"jsonrpc":"2.0","id":131,"method":"tools/call","params":{"name":"audit-surface","arguments":{"config":"audit_mcp.json","output":"mcp_audit"}}}
{"jsonrpc":"2.0","id":132,"method":"tools/call","params":{"name":"calibrate-spiral","arguments":{"config":"cal_mcp.json","output":"mcp_cal"}}}
{"jsonrpc":"2.0","id":133,"method":"tools/call","params":{"name":"export-spiral-crossings","arguments":{"config":"cross_mcp.json","output":"mcp_cross"}}}
{"jsonrpc":"2.0","id":134,"method":"tools/call","params":{"name":"extract-sheet","arguments":{"config":"extract_mcp.json","output":"mcp_es"}}}
{"jsonrpc":"2.0","id":135,"method":"tools/call","params":{"name":"multi-turn","arguments":{"config":"mt_bad_mcp.json","output":"mcp_mt"}}}
{"jsonrpc":"2.0","id":136,"method":"tools/call","params":{"name":"benchmark","arguments":{"output":"mcp_bench_ct","mode":"real","ct":"ct.npy","seconds":0.1}}}
EOF
read_answers
[[ ${#answers[@]} == 37 ]]
check "${answers[0]}" '"protocolVersion":"2025-11-25"'
check "${answers[1]}" '"isError":false'
check "${answers[1]}" '[6,8,32]'
check "${answers[2]}" '"isError":false'
check "${answers[2]}" 'PASS'
check "${answers[3]}" '"isError":false'
check "${answers[4]}" '"isError":false'
check "${answers[5]}" '"isError":true'
check "${answers[6]}" '"isError":false'
check "${answers[7]}" '"isError":false'
check "${answers[8]}" '"isError":false'
check "${answers[8]}" 'COMPLETE'
check "${answers[9]}" '"isError":false'
check "${answers[10]}" '"isError":false'
check "${answers[11]}" '"isError":false'
check "${answers[12]}" '"isError":false'
check "${answers[13]}" '"isError":false'
check "${answers[14]}" '"isError":false'
check "${answers[15]}" '"isError":false'
check "${answers[16]}" '"isError":false'
check "${answers[17]}" '"isError":false'
check "${answers[18]}" '"isError":false'
check "${answers[18]}" 'PAUSED'
check "${answers[19]}" '"isError":false'
check "${answers[19]}" 'COMPLETE'
check "${answers[20]}" '"isError":false'
check "${answers[21]}" '"isError":false'
check "${answers[21]}" 'COMPLETE'
check "${answers[22]}" '"isError":false'
check "${answers[23]}" '"isError":false'
check "${answers[24]}" '"isError":false'
check "${answers[25]}" '"isError":true'
check "${answers[26]}" '"isError":true'
check "${answers[27]}" '"isError":true'
check "${answers[28]}" '"isError":false'
check "${answers[29]}" '"isError":false'
check "${answers[30]}" '"isError":false'
check "${answers[31]}" '"isError":false'
check "${answers[32]}" '"isError":false'
check "${answers[33]}" '"isError":false'
check "${answers[34]}" '"isError":false'
check "${answers[35]}" '"isError":true'
check "${answers[36]}" '"isError":true'

# Exercise EVERY preflight() security block and JSON-RPC error code in mcp.cpp.
printf '{"schema":"sprezzatura-sheet-extract-v1","field":{"url":"https://example.com/a.zarr"}}\n' > "$root/pf_url.json"
printf '{"schema":"sprezzatura-sheet-extract-v1","cache_dir":"/tmp/abs_cache"}\n' > "$root/pf_abs_cache.json"
printf '{"schema":"sprezzatura-sheet-extract-v1","cache_dir":"../escape_cache"}\n' > "$root/pf_esc_cache.json"
printf '{"solver_device":"cuda:0"}\n' > "$root/pf_sdev.json"
printf '{"cudss":"/tmp/libcudss.so"}\n' > "$root/pf_cudss.json"
printf '{"surface":{"flattening":"cuda-slim"}}\n' > "$root/pf_cslim1.json"
printf '{"flatten":"cuda-slim"}\n' > "$root/pf_cslim2.json"
printf '{"provider":"/bin/sh"}\n' > "$root/pf_prov.json"
printf '{"cuda_solver":"/bin/sh"}\n' > "$root/pf_csolv.json"
printf '{"inputs":["../outside.json"]}\n' > "$root/pf_arr_str.json"
printf '{"inputs":[{"path":"../outside.json"}]}\n' > "$root/pf_arr_obj.json"
printf '{"inputs":[{"path":""}]}\n' > "$root/pf_arr_empty.json"
printf '{"ct":""}\n' > "$root/pf_empty_str.json"
printf '{"ct":{"path":""}}\n' > "$root/pf_empty_obj.json"
printf '{"phase":0.5,"grad_mag":1.0,"cos":0.9,"c_parallel":1.0,"c_perp":2.0,"presence":{"path":"../outside.json"}}\n' > "$root/pf_pres.json"
"$binary" mcp --root "$root" > "$parent/answers" <<EOF
$initialize
$initialized
{"jsonrpc":"1.0","id":200,"method":"ping"}
{"jsonrpc":"2.0","id":201,"method":"unknown/method"}
{"jsonrpc":"2.0","id":202,"method":"tools/call","params":[]}
{"jsonrpc":"2.0","id":203,"method":"tools/call","params":{"name":"doctor","arguments":[]}}
{"jsonrpc":"2.0","id":204,"method":"tools/call","params":{"name":"doctor","arguments":{"bogus":1}}}
{"jsonrpc":"2.0","id":205,"method":"tools/call","params":{"name":"extract-sheet","arguments":{"config":"pf_url.json","output":"o_url"}}}
{"jsonrpc":"2.0","id":206,"method":"tools/call","params":{"name":"extract-sheet","arguments":{"config":"pf_abs_cache.json","output":"o_ac"}}}
{"jsonrpc":"2.0","id":207,"method":"tools/call","params":{"name":"extract-sheet","arguments":{"config":"pf_esc_cache.json","output":"o_ec"}}}
{"jsonrpc":"2.0","id":208,"method":"tools/call","params":{"name":"plan","arguments":{"config":"pf_sdev.json"}}}
{"jsonrpc":"2.0","id":209,"method":"tools/call","params":{"name":"plan","arguments":{"config":"pf_cudss.json"}}}
{"jsonrpc":"2.0","id":210,"method":"tools/call","params":{"name":"plan","arguments":{"config":"pf_cslim1.json"}}}
{"jsonrpc":"2.0","id":211,"method":"tools/call","params":{"name":"plan","arguments":{"config":"pf_cslim2.json"}}}
{"jsonrpc":"2.0","id":212,"method":"tools/call","params":{"name":"plan","arguments":{"config":"pf_prov.json"}}}
{"jsonrpc":"2.0","id":213,"method":"tools/call","params":{"name":"plan","arguments":{"config":"pf_csolv.json"}}}
{"jsonrpc":"2.0","id":214,"method":"tools/call","params":{"name":"plan","arguments":{"config":"pf_arr_str.json"}}}
{"jsonrpc":"2.0","id":215,"method":"tools/call","params":{"name":"plan","arguments":{"config":"pf_arr_obj.json"}}}
{"jsonrpc":"2.0","id":216,"method":"tools/call","params":{"name":"plan","arguments":{"config":"pf_arr_empty.json"}}}
{"jsonrpc":"2.0","id":217,"method":"tools/call","params":{"name":"plan","arguments":{"config":"pf_empty_str.json"}}}
{"jsonrpc":"2.0","id":218,"method":"tools/call","params":{"name":"plan","arguments":{"config":"pf_empty_obj.json"}}}
{"jsonrpc":"2.0","id":219,"method":"tools/call","params":{"name":"plan","arguments":{"config":"pf_pres.json"}}}
EOF
read_answers
[[ ${#answers[@]} == 21 ]]
check "${answers[1]}" '-32600'
check "${answers[2]}" '-32601'
check "${answers[3]}" '-32602'
check "${answers[4]}" '-32602'
check "${answers[5]}" 'invalid tool argument'
check "${answers[6]}" 'remote URLs'
check "${answers[7]}" 'cache_dir must be relative'
check "${answers[8]}" 'invalid local path'
check "${answers[9]}" 'requires CPU'
check "${answers[10]}" 'CUDA'
check "${answers[11]}" 'CUDA'
check "${answers[12]}" 'CUDA'
check "${answers[13]}" 'external executables'
check "${answers[14]}" 'external executables'
check "${answers[15]}" 'invalid local path'
check "${answers[16]}" 'invalid local path'
check "${answers[17]}" 'missing local input'
check "${answers[18]}" 'missing local input'
check "${answers[19]}" 'missing local input'
check "${answers[20]}" 'invalid local path'
