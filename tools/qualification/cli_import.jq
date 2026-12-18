# Assess each scope independently. A CPU-only success cannot certify CUDA or SLIM.
def digest: type == "string" and test("^[a-f0-9]{64}\\z");
def present: . != null and . != false and . != "" and . != [] and . != {} and . != 0;
def same_outputs($keys):
    . as $step |
    ($step.identical | type == "array") and
    all($keys[]; . as $key |
        ($step.identical | index($key) != null) and
        ($step.baseline[$key] | digest) and $step.baseline[$key] == $step.candidate[$key]);
def resident:
    .status == "PASS" and .method == "slim" and .solver == "cuda-slim" and
    .recipe == "cuda-resident-fp64-v1" and .backend == "cuda-resident" and
    (.gpu | present) and (.source_sha256 | digest) and (.runtime_sha256 | digest);
def verdict($passed):
    if . == null then "NOT_RUN" elif .status == "FAIL" then "FAIL"
    elif $passed then "PASS" else "INCONCLUSIVE" end;

if length != 1 then error("expected one verification receipt") else .[0] end |
if .head != $source.temporary_cli_commit or .baseline.sha != $source.baseline or
   .dirty != false or .core.matches_pin != true or
   .reference_core_tree != $source.reference_core_tree or
   .candidate_core_tree != $source.candidate_core_tree then error("unexpected CLI or Core identity") else . end |
.steps as $steps |
if ($steps | keys) != ($required | sort) or ($steps | length) == 0 or
   any($steps[]; (.status | type) != "string") then error("incomplete CLI verification receipt") else . end |
if .status != "PASS" and .status != "FAIL" then error("unexpected verifier verdict") else . end |
["legacy.parameterize","native._lscm","native._pieces","original.make_map",
 "matrix.lscm.patches","matrix.lscm.sheet","native_sheet.mean_value_map",
 "native.pipeline.default.charts","field.solve.chunks"] as $products |
($checks - ["e2e-native"]) as $cpu_checks |
[$cpu_checks[] | select(. as $name | $steps | has($name))] as $ran |
[
    if ($steps.flags.approved_removals | present) then "review historical approved flags" else empty end,
    if $steps.golden and (($steps.golden.resource_failures | present) or
        ($steps.golden | same_outputs($products) | not)) then "CPU golden products" else empty end,
    ($ran[] | select($steps[.].status != "PASS"))
] as $pending |
(if any($ran[]; $steps[.].status == "FAIL") then "FAIL"
 elif $ran == [] then "NOT_RUN"
 elif $pending != [] or $ran != $cpu_checks then "INCONCLUSIVE" else "PASS" end) as $cpu |
($steps["e2e-native"] | verdict(resident)) as $cuda |
($steps["historical-slim"] | verdict(.status == "PASS" and
    same_outputs(["native.pipeline.slim.charts"]))) as $control |
($pending + [
    if $cuda != "PASS" and $cuda != "NOT_RUN" then "resident GPU SLIM execution" else empty end,
    if $control != "PASS" and ($control != "NOT_RUN" or ($steps.golden and $steps["e2e-native"]))
    then "historical native SLIM golden" else empty end
]) as $outstanding |
(.status == "FAIL" or any($steps[]; .status == "FAIL")) as $failed |
(if $failed then "FAIL" elif $outstanding != [] then "INCONCLUSIVE" else "PASS" end) as $status |
{status: $status, requested_steps: $required, outstanding: $outstanding,
 cpu: $cpu, cuda: $cuda, historical_slim: $control,
 candidate_comparison: (if $cpu == "FAIL" or $cuda == "FAIL" then "FAIL"
    elif $cpu == "PASS" and $cuda == "PASS" then "PASS" else "INCONCLUSIVE" end),
 full_comparison: (if $failed or ($checks - $required) == [] then $status else "INCONCLUSIVE" end)}
