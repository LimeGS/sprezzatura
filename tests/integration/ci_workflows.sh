#!/usr/bin/env bash
# Check the active workflows and native CI tools without running workflow commands.
set -eu
cd "$(dirname "$0")/../.."
source tests/unit/ci_test_helpers.sh
root=$PWD
grep -Fxq 'check-fast verify-pilot: bench-check' Makefile

# Read libyaml's syntax tree through Ruby's standard library. Preserve "on" and all scalar values.
parse_yaml() {
    ruby --disable-gems -rpsych -rjson - "$@" <<'RUBY'
def data(node)
  case node
  when Psych::Nodes::Scalar then node.value
  when Psych::Nodes::Sequence then node.children.map { |item| data(item) }
  when Psych::Nodes::Mapping
    node.children.each_slice(2).each_with_object({}) do |(key, value), out|
      abort "Expected a scalar key" unless key.scalar?
      abort "Duplicate key: #{key.value}" if out.key?(key.value)
      out[key.value] = data(value)
    end
  else abort "Unexpected YAML node: #{node.class}"
  end
end
docs = {}
ARGV.each do |path|
  name = File.basename(path, ".*")
  if path.include?("ubuntu-deps/")
    name = "ubuntu-deps"
  end
  abort "Duplicate workflow: #{name}" if docs.key?(name)
  stream = Psych.parse_stream(File.binread(path), filename: path)
  abort "Expected one document in #{path}" unless stream.children.size == 1
  docs[name] = data(stream.children.first.root)
end
puts JSON.generate(docs)
RUBY
}

shopt -s dotglob
parse_yaml .github/workflows/*.y*ml .github/actions/runner-guard/action.yml .github/actions/ubuntu-deps/action.yml > "$work/workflows"
printf 'on: push\non: pull_request\n' > "$work/duplicate.yml"
expect 1 'Duplicate key: on' parse_yaml "$work/duplicate.yml"
printf 'steps: [\n' > "$work/broken.yml"
expect 1 'Psych::SyntaxError' parse_yaml "$work/broken.yml"
bash tools/ci/ci_accelerators.sh --pins > "$work/pins"
c++ -std=c++20 -Wall -Wextra -Werror tests/integration/ci_workflows.cpp -o "$work/check"
"$work/check" "$work/pins" < "$work/workflows" > "$work/commands"
while IFS= read -r -d '' command; do
    bash -n <<< "$command"
done < "$work/commands"

reject() {
    jq "$1" "$work/workflows" > "$work/changed"
    expect 1 "$2" "$work/check" "$work/pins" < "$work/changed"
}
reject '.pages.jobs.site.steps[].run |= if . then sub("make docs-ste"; "echo skipped") else "" end' 'missing make docs-ste'
reject '.pages.jobs.site.steps[].run |= if . then sub("make docs-ste PYTHON=python"; "make docs-ste PYTHON=python || echo \"::warning::docs-ste\"") else "" end' 'unexpected ::warning::docs-ste'
reject '."ci-fast".jobs.fast.steps[].run |= if . then sub("make docs-ste PYTHON=python"; "make docs-ste PYTHON=python || echo \"::warning::docs-ste\"") else "" end' 'unexpected ::warning::docs-ste'
reject '.pages.jobs.site.steps[].run |= if . then sub("make docs-site"; "echo skipped") else "" end' 'missing make docs-site'
reject '."ci-fast".jobs.fast.steps[].run |= if . then sub("make docs-browser-test"; "echo skipped") else "" end' 'missing make docs-browser-test'
reject '."ci-fast".jobs.fast.steps[].run |= if . then sub("shellcheck"; "echo skipped") else "" end' 'missing shellcheck'
reject '."ci-fast".jobs.fast.steps[].run |= if . then sub("clang-format --dry-run --Werror"; "echo skipped") else "" end' 'missing clang-format --dry-run --Werror'
reject '."ci-fast".jobs.fast.steps[].run |= if . then sub("npm --prefix tools/docs-ui run format:check"; "echo skipped") else "" end' 'missing npm --prefix tools/docs-ui run format:check'
reject '.migration.jobs."studio-web".steps[].run |= if . then sub("npm run lint"; "echo skipped") else "" end' 'missing npm run lint'
reject '.migration.jobs."installed-science".steps[].run |= if . then sub("bash tools/ci/run_clang_tidy.sh --build \"\\$RUNNER_TEMP/grid\" --jobs 4"; "echo clang-tidy not installed") else "" end' 'missing bash tools/ci/run_clang_tidy.sh'
reject '.migration.jobs."installed-science".steps[].run |= if . then sub("bash tools/ci/run_clang_tidy.sh --build \"\\$RUNNER_TEMP/grid\" --jobs 4"; "bash tools/ci/run_clang_tidy.sh --build \"$RUNNER_TEMP/grid\" --jobs 4 || echo \"clang-tidy not installed on runner; skipping\"") else "" end' 'unexpected clang-tidy not installed'
reject '."ubuntu-deps".runs.steps[0].run |= sub("clang-tidy"; "removed")' 'missing clang-tidy'
reject '."ubuntu-deps".runs.steps[0].run |= sub("clang-format"; "removed")' 'missing clang-format'
reject '."ubuntu-deps".runs.steps[0].run |= sub("shellcheck"; "removed")' 'missing shellcheck'
reject '."ci-fast".jobs.fast."timeout-minutes" = "31"' 'fast budget'
reject '."ci-fast".jobs.fast.steps[].run |= if . then sub("make -j4 docs-audit"; "make -j8 docs-audit") else "" end' 'missing make -j4'
reject '."ci-fast".jobs.fast.steps[0].uses = "actions/checkout@main"' 'unpinned action'
reject '."ci-fast".jobs.fast.steps[0].with."persist-credentials" = "true"' 'unsafe checkout'
reject '."ci-fast".jobs.fast.if = "github.event.repository.private"' 'repository.private'
reject '.migration.jobs.preflight.steps[1].with.docker = "false"' 'wrong Docker guard'
reject '.migration.jobs."installed-science".steps[].run |= if . then sub("ctest "; "ctest -R grid ") else "" end' 'missing'
reject '.action.runs.steps[0].run += "\nsudo true"' 'privileged command'
cat "$work/pins" "$work/pins" > "$work/duplicate"
expect 1 'duplicate pin' "$work/check" "$work/duplicate" < "$work/workflows"
sed 's/--hash=sha256:/--hash=sha256:X/' "$work/pins" > "$work/invalid"
expect 1 'invalid hash' "$work/check" "$work/invalid" < "$work/workflows"

cd "$work"
mock 'fake tidy' <<'SH'
[[ $1 == -p && $3 == "--config-file=$PWD/.clang-tidy" &&
   $4 == "--warnings-as-errors=*" && $9 == "$PWD/engine/src/workflow/json.cpp" ]]
cp "$2/compile_commands.json" "$TMPDIR/clean.json"
echo diagnostic >&2
exit 9
SH
command=$(cat <<'COMMAND'
ccache c++ -pipe -Werror -fsanitize=address '-DNAME=a b' '$(touch EXPANDED)' -c workflow/json.cpp
COMMAND
)
jq -n --arg directory "$root/engine/src" --arg command "$command" '
    {directory: $directory, file: "workflow/json.cpp", command: $command} |
    [., ., . + {arguments: ["sccache", "c++", "-DSPREZZATURA_SDK", "--coverage", "-c", .file]},
     . + {file:"workflow/afv.cpp"}, . + {file:"workflow/ignored.cu"},
     . + {file:"../tests/ignored.cpp"}, . + {file:"sampling/ct.cpp"}]
' > compile_commands.json
expect 1 'failed on 2/2' bash "$root/tools/ci/run_clang_tidy.sh" --build "$work" \
    --clang-tidy "$work/bin/fake tidy" --jobs 1 --files "$root/engine/src/workflow"
grep -Fq 'json.cpp [SDK] (exit 9)' stderr
[[ $(grep -Fxc diagnostic stderr) == 2 && ! -e EXPANDED ]]
jq -e '
    length == 2 and all(.[]; has("command") | not) and
    .[0].arguments == ["c++", "-DNAME=a b", "$(touch EXPANDED)", "-c", "workflow/json.cpp"] and
    .[1].arguments == ["c++", "-DSPREZZATURA_SDK", "-c", "workflow/json.cpp"]
' clean.json > /dev/null

mock 'fake gcov' <<'SH'
[[ $1 == --json-format && $2 == --stdout && $PWD == "$TMPDIR" ]]
cat "$3"
SH
jq -n --arg root "$root" '
    def record($file; $count): {file: $file, lines: [{line_number: 1, count: $count}]};
    "engine/src/workflow/json.cpp" as $source |
    [{files: [record($source; 0), record("engine/tests/tests.cpp"; 1)]},
     {files: [record($root + "/" + $source; 2), record("apps/native/main.cpp"; 0),
              record("engine/include/wf/json.hpp"; 0), record("engine/fuzz/test.cpp"; 1),
              record("engine/../../outside.cpp"; 1)]}]
' > fixtures
jq '.[0]' fixtures > a.gcda
jq '.[1]' fixtures > b.gcda
: > empty.gcda
mkdir -p engine/tests
echo invalid > engine/tests/skip.gcda
expect 1 '33.33% is below threshold 33.34%' bash "$root/tools/ci/run_coverage.sh" \
    --build "$work" --gcov "$work/bin/fake gcov" --min-line-coverage=33.34 --json-out results/coverage.json
cmp stdout results/coverage.json
jq -e '
    .tool == "fake gcov" and .gcda_files == 3 and .files_measured == 3 and
    .lines_total == 3 and .lines_covered == 1 and .line_coverage_pct == 33.33 and
    .per_directory["engine/src/workflow"].line_coverage_pct == 100
' stdout > /dev/null
