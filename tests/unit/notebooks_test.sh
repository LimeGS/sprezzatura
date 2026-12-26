#!/usr/bin/env bash
# Validate notebook inventory, syntax, parameters, CLI commands, links and controlled English.
set -euo pipefail
cd "$(dirname "$0")/../.."
export LC_ALL=C
books=(
    00_end_to_end/01_full_scroll_pipeline
    00_end_to_end/02_single_volume_run_and_resume
    01_inference/01_fibres_ridge_and_qual
    01_inference/02_winding_surface_scroll
    01_inference/03_tiled_models_lasagna_and_arrival
    02_field/01_prepare_observations_and_constraints
    02_field/02_coarse_and_fine_solvers_gpu_cpu
    02_field/03_scroll_tiles_merge_and_global_sweeps
    02_field/04_spiral_calibration_and_field_correction
    02_field/05_build_field_from_drive
    03_surfaces/01_mesh_and_slab_extraction
    03_surfaces/02_spiral_turns_ranges_stitch_and_splice
    03_surfaces/03_charts_topology_and_handle_cutting
    04_flattening_and_export/01_flattening_lscm_slim_and_spiral
    04_flattening_and_export/02_render_tifxyz_sheets_and_uvw
    04_flattening_and_export/03_surface_audit_pyramids_and_atlas
)
sdk=python/sprezzatura/examples
readme=notebooks/README.md
sha256sum -c <<'PINS'
22c89fcecfa66a7b44b7e05b62f3bbb2795ba58b95caf31fbe0db92c5c614920  python/sprezzatura/examples/prepared_cpu.ipynb
003108a515ddd539d86fff61cdfbe75a80e3909918cbb246cadc9b41bd858a31  python/sprezzatura/examples/prepared_mesh.ipynb
PINS
diff -u <(printf 'notebooks/%s.ipynb\n' "${books[@]}"; printf '%s\n' "$sdk"/prepared_{cpu,mesh}.ipynb) \
    <(find notebooks "$sdk" -name '*.ipynb' | sort)
commands=$(jq -r '.commands[].command | join(" ")' apps/native/catalogue.json)
colab=https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main
bash -n notebooks/common.sh

prose() {
    local file=$1 text=$2 link
    while IFS= read -r link; do
        case $link in http://*|https://*|\#*) continue ;; esac
        [[ -e ${file%/*}/${link%%#*} ]] || { echo "$file: broken link $link" >&2; exit 1; }
    done < <(awk '/^ *(~~~|```)/ {f=!f} !f' <<< "$text" | grep -oE '\]\([^)[:space:]]+\)' | cut -c3- | sed 's/)$//')
    awk -v file="$file" -f tests/unit/notebook_english.awk <<< "$text"
}
prose "$readme" "$(< "$readme")"

for file in "$sdk"/prepared_{cpu,mesh}.ipynb "${books[@]/#/notebooks/}"; do
    if [[ $file == notebooks/* ]]; then file+=.ipynb; fi
    echo "$file"
    grep -Fq "]($(realpath --relative-to=notebooks "$file"))" "$readme"
    jq -e '
        .nbformat==4 and .nbformat_minor>=5 and .metadata.kernelspec.language=="python"
        and (.cells|length)>0 and ([.cells[].id]|unique|length)==(.cells|length)
        and all(.cells[]; (.id|type=="string" and length>0) and
            (.cell_type=="markdown" or (.cell_type=="code" and .outputs==[] and .execution_count==null)))
    ' "$file" >/dev/null
    if [[ $file == "$sdk/"* ]]; then
        jq -j '.cells[]|select(.cell_type=="code")|(.source|join("")),"\u0000"' "$file" |
            while IFS= read -r -d '' cell; do
                "${PYTHON:-python3.12}" -I -m ast <<< "$cell" >/dev/null
            done
        continue
    fi
    grep -Fq "$colab/$file" "$readme"
    jq -e --arg badge "$colab/$file" '
        .cells[0].id=="overview" and .cells[0].cell_type=="markdown" and
        (.cells[0].source|join("")|contains($badge) and contains("| --- |") and contains("(../../docs/")) and
        ([.cells[]|select(.cell_type=="markdown")]|length)>=4
    ' "$file" >/dev/null
    jq -e '
        .cells as $c | all(range(0; $c|length); . as $i |
            $c[$i].cell_type=="markdown" or
            ($i>0 and $c[$i-1].cell_type=="markdown" and ($c[$i].source|join("")|startswith("%%bash\n"))))
        and $c[2].id=="params" and $c[4].id=="bootstrap" and
        ($c[2].source|join("")|test("(?m)^SYNTHETIC_SMOKE=(true|false)$")) and
        ($c[2].source|map(select(test("^[A-Z][A-Z_0-9]*="))|split("=")[0])) as $params |
        ($params|unique|length)==($params|length) and
        (["DRIVE_ROOT","SCROLL_ID","SCAN_ID","SYNTHETIC_SMOKE"]-$params)==[]
    ' "$file" >/dev/null
    prose "$file" "$(jq -r '.cells[]|select(.cell_type=="markdown")|.source|join("")+"\n"' "$file")"
    code=$(jq -er '.cells[]|select(.cell_type=="code")|.source|join("")|.[7:]' "$file")
    if grep -E 'components/(core|cli)|(^|[^[:alnum:]])(python[0-9.]*|pip[0-9]*|exec|eval)([^[:alnum:]]|$)' <<< "$code"; then exit 1; fi
    jq -j '.cells[]|select(.cell_type=="code")|(.source|join("")|.[7:]),"\u0000"' "$file" |
        while IFS= read -r -d '' cell; do bash -n <<< "$cell"; done
    while read -r cmd; do
        grep -Fxq "$cmd" <<< "$commands" || { echo "$file: unknown command: $cmd" >&2; exit 1; }
    done < <(grep -oE 'spz ((scroll|prepared) )?[a-z0-9-]+' <<< "$code" | cut -c5-)
    # Check shell globals and jq environment lookups in both real and synthetic branches.
    awk -F"'" '
        /^ +demo$/ {known["field"]=known["mask"]=known["spacing"]=known["ct"]=1}
        {
            line=""
            while(match($0,/env\.[a-zA-Z_][a-zA-Z_0-9]*/)){
                used[substr($0,RSTART+4,RLENGTH-4)]=1
                $0=substr($0,1,RSTART-1) substr($0,RSTART+RLENGTH)
            }
            for(i=1;i<=NF;i++){
                if(!quoted) line=line $i
                if(i<NF) quoted=!quoted
            }
            if(match(line,/^[[:space:]]*for [a-zA-Z_]+ in /)){
                split(line,parts," ")
                known[parts[2]]=1
            }
            refs=line
            while(match(line,/[a-zA-Z_][a-zA-Z_0-9]*([+])?=/)){
                key=substr(line,RSTART,RLENGTH-1); sub(/[+]$/,"",key); known[key]=1
                line=substr(line,RSTART+RLENGTH)
            }
            while(match(refs,/\$\{?[a-zA-Z_][a-zA-Z_0-9]*/)){
                key=substr(refs,RSTART,RLENGTH);sub(/^\$\{?/,"",key)
                used[key]=1; refs=substr(refs,RSTART+RLENGTH)
            }
        }
        END{
            split("PWD RANDOM RUN_ROOT SPREZZATURA_BIN WF_CUDA_LIBRARY WF_SLIM_LIBRARY SWEEP_TARGET frame provider fixture device work",external," ")
            for(i in external) known[external[i]]=1
            for(key in used) if(!(key in known)) {print "Undefined:",key;bad=1}
            exit bad
        }' <<< "$code"
    awk '/^[[:space:]]*#/ {sub(/^[[:space:]]*#[[:space:]]*/,"");print}' <<< "$code" |
        awk -v file="$file" -v comment=1 -f tests/unit/notebook_english.awk
done
