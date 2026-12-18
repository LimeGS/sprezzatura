# Independently check the archived probes' products before accepting a zero exit.
def haswell:
    {"legacy.parameterize":"4186388e32f3e0a61c5af996fe117ec5cc61b855e8f84c0091e2d0718861892f",
     "matrix.lscm.patches":"e4091a8a45ed2334f82fa370c95be374d4d73d201701975e097ceea2852ad598",
     "native_sheet.mean_value_map":"056305f5f6de05dca180ba4d7de025fb79d4d9dd5bd9f2df7d57025f604799d8"};
def portable($pins):
    . as $run |
    .scope == "portable-cpu" and .failed == [] and (.resource_failures // {}) == {} and
    .uv_atol == 1e-8 and (.uv | keys) == ($fixture[0] | keys) and
    all($pins | keys[]; . as $key |
        if $run.uv | has($key) then
            $run.uv[$key] |
            .sha256 == $run.candidate[$key] and .with_reference_uv == $pins[$key] and
            (.max_abs | type == "number" and . >= 0 and . <= 1e-8) and .nonpositive_faces == 0
        else $run.candidate[$key] == $pins[$key] end);
def exact($pins):
    .baseline == .current and .baseline == .candidate and .resource_failures == {} and
    (if $mode == "--ci" then
        (.shared_runtime.recorded_profile.openblas_coretype // "Haswell") as $core |
        .measurements as $cost |
        all("baseline","current","candidate"; ($cost[.].openblas_cores | unique) == [$core]) and
        (if $core == "SkylakeX" then .scope == "golden-cpu" and .baseline == $pins
         else $core == "Haswell" and .scope == "ci-haswell-cpu" and .baseline == ($pins + haswell) end)
     else .scope == "golden-cpu" and
        ($mode == "" or ($mode == "--recorded" and .baseline == $pins and
            .recorded_receipt_sha256 == "9df97bee2b4c51bfa50fbb999e11522eaafefb84c584e893090a5dfb29105dec"))
     end);

length == 1 and (.[0] |
    $recorded[0].golden.baseline as $pins |
    .status == "PASS" and .source.monorepo == $archive and
    .shared_runtime.dependency_graph.sha256 == $graph and
    (.candidate | keys) == ($pins | keys) and all(.candidate[]; test("^[a-f0-9]{64}\\z")) and
    (if $mode == "--portable" then portable($pins) else exact($pins) end))
