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
parse_yaml .github/workflows/*.y*ml .github/actions/runner-guard/action.yml .github/actions/ubuntu-deps/action.yml .github/dependabot.yml > "$work/workflows"
printf 'on: push\non: pull_request\n' > "$work/duplicate.yml"
expect 1 'Duplicate key: on' parse_yaml "$work/duplicate.yml"
printf 'steps: [\n' > "$work/broken.yml"
expect 1 'Psych::SyntaxError' parse_yaml "$work/broken.yml"
bash tools/ci/ci_accelerators.sh --pins > "$work/pins"
c++ -std=c++20 -Wall -Wextra -Werror tests/integration/ci_workflows.cpp -o "$work/check"
ci_lock_files=(tools/ci/locks/ci-*.txt)
"$work/check" "$work/pins" "${ci_lock_files[@]}" < "$work/workflows" > "$work/commands"
while IFS= read -r -d '' command; do
    bash -n <<< "$command"
done < "$work/commands"

reject() {
    jq "$1" "$work/workflows" > "$work/changed"
    expect 1 "$2" "$work/check" "$work/pins" "${ci_lock_files[@]}" < "$work/changed"
}
reject '.pages.jobs.build.steps[].run |= if . then sub("make docs-ste"; "echo skipped") else "" end' 'missing make docs-ste'
reject '.pages.jobs.build.steps[].run |= if . then sub("make docs-site"; "echo skipped") else "" end' 'missing make docs-site'
reject '.pages.jobs.build.steps[] |= if (.uses? // "" | startswith("actions/setup-node@")) then .with."package-manager-cache" = "false" else . end' 'disabled npm cache'
reject '.pages.jobs.build.permissions = {"contents": "read", "pages": "write"}' 'unexpected job permissions'
reject '.pages.jobs.deploy.environment.name = "production"' 'unsafe Pages deployment'
reject '.pages.jobs.deploy.if |= sub("SPREZZATURA_PAGES_READY"; "OTHER_VAR")' 'missing vars.SPREZZATURA_PAGES_READY'
reject '."ci-fast".jobs.docs.steps[].run |= if . then sub("make docs-browser-test"; "echo skipped") else "" end' 'missing make docs-browser-test'
reject '."ci-fast".jobs.docs.steps[].run |= if . then sub("shellcheck -S warning"; "echo skipped") else "" end' 'missing shellcheck -S warning'
reject '."ubuntu-deps".runs.steps[0].run |= sub("shellcheck"; "removed")' 'missing shellcheck'
reject '."ci-fast".jobs.docs."timeout-minutes" = "31"' 'fast budget'
reject '."ci-fast".jobs.native."timeout-minutes" = "31"' 'fast budget'
reject '."ci-fast".jobs.docs.steps[].run |= if . then sub("make -j4 docs-audit"; "make -j8 docs-audit") else "" end' 'missing make -j4'
reject '."ci-fast".jobs.docs.steps[0].uses = "actions/checkout@main"' 'unpinned action'
reject '."ci-fast".jobs.docs.steps[0].with."persist-credentials" = "true"' 'unsafe checkout'
reject '."ci-fast".jobs.native.steps[0].with."persist-credentials" = "true"' 'unsafe checkout'
reject '."ci-fast".jobs.native.steps[].run |= if . then sub("-DCMAKE_CXX_COMPILER_LAUNCHER=ccache"; "") else "" end' 'missing -DCMAKE_CXX_COMPILER_LAUNCHER=ccache'
reject '."ci-fast".jobs.fast.if = "github.event.repository.private"' 'repository.private'
reject '."ci-fast".jobs.fast.if = "success()"' 'fast gate must run always()'
reject '."ubuntu-deps".runs.steps[1].run += "\necho PIP_NO_CACHE_DIR=1"' 'unexpected PIP_NO_CACHE_DIR=1'
reject '."ubuntu-deps".runs.steps[2].with.cache = ""' 'ubuntu-deps pip cache'
reject '."ubuntu-deps".runs.steps[2].with.cache = "pip"' 'ubuntu-deps pip cache'
reject '."ubuntu-deps".inputs."cache-dependency-path".default = "docs/requirements.txt"' 'cache-dependency-path default'
reject '."ubuntu-deps".runs.steps[0].if = "inputs.apt == '\''true'\''"' 'ubuntu-deps browser apt condition'
reject '."ci-fast".jobs."python-lint".steps[1].with |= del(."cache-dependency-path")' 'missing ubuntu-deps cache-dependency-path'
reject '."ci-fast".jobs.native.steps[1].with."cache-dependency-path" = "docs/requirements.txt"' 'unexpected ubuntu-deps cache-dependency-path'
reject '."ci-fast".jobs."studio-web".steps[1].with.browser = "false"' 'studio-web needs browser deps'
reject '."ci-fast".jobs."studio-web".steps |= map(select((.uses? // "" | startswith("actions/cache@")) | not))' 'missing cache for PLAYWRIGHT_BROWSERS_PATH'
reject '."ci-fast".jobs."studio-web".steps[].run |= if . then sub("npm run test:e2e:smoke"; "echo skipped") else "" end' 'missing npm run test:e2e:smoke'
reject '.migration.jobs."studio-web".steps[].run |= if . then sub("npm run test:e2e:mocked"; "echo skipped") else "" end' 'missing npm run test:e2e:mocked'
reject '.migration.jobs."studio-web".steps[].run |= if . then sub("npm run test:e2e:native"; "echo skipped") else "" end' 'missing npm run test:e2e:native'
reject '.migration.jobs."installed-science".steps[].run |= if . then sub(" --full"; "") else "" end' 'missing bash tools/ci/native_studio.sh "$RUNNER_TEMP/grid/sprezzatura" --full'
reject '.migration.jobs.preflight.steps[1].with.docker = "false"' 'wrong Docker guard'
reject '.migration.jobs.pilot.steps += [{"run": "cmake -DWF_SANITIZE=ON"}]' 'unexpected WF_SANITIZE'
reject '.migration.jobs."installed-science".steps[1].with."python-version" = "3.12.12"' 'unexpected Python version'
reject '.migration.jobs."installed-science".steps[-1].with."if-no-files-found" = "error"' 'masks setup failure'
reject '.migration.jobs."installed-science".steps[-1].with."if-no-files-found" = "invalid"' 'invalid if-no-files-found'
reject '.migration.jobs."installed-science".steps[-1].with."if-no-files-found" = "${{ failure() && '\''warn'\'' || '\''error'\'' }}"' 'status check function outside if: failure()'
reject '.migration.jobs."installed-science".steps[-1].with."if-no-files-found" = "${{ success() }}"' 'status check function outside if: success()'
reject '.migration.jobs."installed-science".steps[0].env = {"STATUS": "${{ always() }}"}' 'status check function outside if: always()'
reject '.migration.jobs."installed-science".steps[0].env = {"STATUS": "${{ cancelled() }}"}' 'status check function outside if: cancelled()'
reject '.migration.jobs."installed-science".steps[].run |= if . then sub("ctest "; "ctest -R grid ") else "" end' 'missing'
reject '.migration.jobs.pilot.steps[].run |= if . then sub("--require-hashes "; "") else "" end' 'unhashed pip install'
reject '.release.jobs.publish.environment.name = "production"' 'unsafe release deployment'
reject '.release.jobs.publish.if |= sub("SPREZZATURA_RELEASE_READY"; "OTHER_VAR")' 'missing vars.SPREZZATURA_RELEASE_READY'
reject '.release.jobs.publish.steps[].run |= if . then sub("--verify-tag"; "") else "" end' 'missing --verify-tag'
reject '.release.jobs.publish.steps[4] = {"uses": "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1", "with": {"persist-credentials": "false"}}' 'missing SLSA provenance attestation'
reject '.release.jobs."package-sdk".permissions = {"contents": "write"}' 'unexpected job permissions'
reject '.action.runs.steps[0].run += "\nsudo true"' 'privileged command'
reject '.dependabot.updates |= map(if ."package-ecosystem" == "uv" and .directory == "/studio" then ."package-ecosystem" = "pip" else . end)' 'studio must use uv, not pip'
reject '.dependabot.updates |= map(if ."package-ecosystem" == "docker" and .directory == "/studio/deploy" then .ignore |= map(if ."dependency-name" == "python" then ."update-types" = ["version-update:semver-major"] else . end) else . end)' 'missing dependabot ignore for python: version-update:semver-minor'
reject '.dependabot.updates |= map(if ."package-ecosystem" == "docker" and .directory == "/studio/deploy" then .ignore |= map(select(."dependency-name" != "ghcr.io/astral-sh/uv")) else . end)' 'missing dependabot ignore for ghcr.io/astral-sh/uv'
reject '.dependabot.updates |= map(select((."package-ecosystem" == "docker-compose" and .directory == "/studio") | not))' 'missing dependabot entry: docker-compose /studio'
reject '.dependabot.updates |= map(if ."package-ecosystem" == "docker-compose" and .directory == "/studio" then del(.ignore) else . end)' 'missing dependabot ignore for postgres: version-update:semver-major'
reject '.dependabot.updates |= map(select((."package-ecosystem" == "pip" and .directory == "/docs") | not))' 'missing dependabot entry: pip /docs'
reject '.dependabot.updates |= map(select((."package-ecosystem" == "pip" and .directory == "/tools/ci/locks") | not))' 'missing dependabot entry: pip /tools/ci/locks'
reject '.dependabot.updates |= map(if ."package-ecosystem" == "pip" and .directory == "/tools/ci/locks" then del(.ignore) else . end)' 'missing dependabot ignore for uv: version-update:semver-major'
cat "$work/pins" "$work/pins" > "$work/duplicate"
expect 1 'duplicate pin' "$work/check" "$work/duplicate" "${ci_lock_files[@]}" < "$work/workflows"
sed 's/--hash=sha256:/--hash=sha256:X/' "$work/pins" > "$work/invalid"
expect 1 'invalid hash' "$work/check" "$work/invalid" "${ci_lock_files[@]}" < "$work/workflows"
sed 's/--hash=sha256:/--hash=sha256:X/' tools/ci/locks/ci-build.txt > "$work/invalid-ci-lock"
expect 1 'invalid hash' "$work/check" "$work/pins" "$work/invalid-ci-lock" tools/ci/locks/ci-lint.txt tools/ci/locks/ci-numpy.txt tools/ci/locks/ci-uv.txt < "$work/workflows"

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
