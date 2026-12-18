# Shared identity checks for the retired CLI. Never restore it into the checkout.
unset GIT_DIR GIT_COMMON_DIR GIT_INDEX_FILE GIT_WORK_TREE GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES
export GIT_NO_REPLACE_OBJECTS=1
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
archive=d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2
verifier_sha256=6a902b7721ec4c85b761bb868bb63081fc1f8c4c282ddc846af1f052c3ebe83c

fail() { echo "$*" >&2; exit 1; }

check_archive() {
    local head=$1 dirty
    local -a pins=(provenance/{active.lock,import,sources.lock}.json
        records/evidence/20261212-cpu.json tests/fixtures/oracle/uv-2.1.1.json)
    git -C "$root" diff --quiet "$archive" "$head" -- "${pins[@]}" ||
        fail "historical inputs changed or unavailable; use a full clone"
    dirty=$(git -C "$root" status --porcelain -- components/{cli,core} provenance "${pins[@]}" \
        tools/qualification/{cli_archive,golden_cpu,verify_cli_import}.sh tools/qualification/{cli_import,golden_cpu}.jq)
    [[ -z $dirty && ! -e "$root/components/cli" ]] || fail "uncommitted science, provenance or verification changes"
    # Check every retained Core blob and mode against the pre-retirement tree.
    git -C "$root" ls-tree -rz "$archive:components/core" | grep -zv '\.py$' > "$tmp/retained"
    git -C "$root" ls-tree -rz "$head:components/core" | cmp - "$tmp/retained" ||
        fail "retained Core tree drift"
    cli_tree=$(git -C "$root" rev-parse --verify "$archive:components/cli")
    core_tree=$(git -C "$root" rev-parse --verify "$archive:components/core")
    jq -e --arg cli "$cli_tree" --arg core "$core_tree" \
        '.active_trees.cli == $cli and .active_trees.core == $core' \
        "$root/provenance/import.json" >/dev/null || fail "candidate CLI or Core tree drift"
}

external_output() {
    [[ -n $1 ]] || fail "missing --output"
    output=$(realpath -m -- "$1")
    [[ $output/ != "$root/"* ]] || fail "output must be outside the checkout"
    [[ ! -e $output && ! -L $output ]] || fail "output already exists"
}
