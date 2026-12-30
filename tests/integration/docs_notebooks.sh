#!/usr/bin/env bash
# Run the trusted SDK cells and the Bash workflows against one local Linux build.
set -euo pipefail
build=$(realpath -e "${1:?pass a workflow build directory}")
export PYTHONPATH="$PWD/python/sprezzatura/src"
export WF_SOLVER_LIBRARY="$build/libwf_solver.so"
export SPREZZATURA_LIBRARY="$build/libsprezzatura.so"
unset PYTHONOPTIMIZE
"$PYTHON" -P -c 'import numpy'
bash tests/unit/notebooks_test.sh

# Exercise the published CLI block with the published array generator.
(
    page=$PWD/docs/pipeline/README.md
    scratch=$(mktemp -d)
    trap 'rm -rf "$scratch"' EXIT
    cd "$scratch"
    export PATH="$build:$PATH"
    awk '/^### Create the inputs$/ {section=1}
         section && /^```python$/ {body=1; next}
         body && /^```$/ {exit}
         body' "$page" | "$PYTHON" -P -
    awk '/^## Run one stage at a time$/ {section=1}
         section && /^```sh$/ {body=1; next}
         body && /^```$/ {exit}
         body' "$page" | bash -eu > stages.jsonl
    jq -es '
        map(.status) == ["PLANNED","PAUSED","PAUSED","PAUSED","PAUSED","COMPLETE","COMPLETE","PASS"]
        and (.[1:6] | map(.last_stage)) == ["prepare","field","mesh","flatten","render"]
        and (.[1:5] | all(.reason=="stage_limit"))
    ' stages.jsonl >/dev/null
    echo "Verified the staged plane in the pipeline guide."
)
for book in python/sprezzatura/examples/prepared_{cpu,mesh}.ipynb; do
    echo "Running $book"
    jq -er '.cells[] | select(.cell_type=="code") | .source | join("")' "$book" | "$PYTHON" -P -
done
bash tests/integration/colab_workflow.sh "$build/sprezzatura"
echo 'All notebook checks passed.'
