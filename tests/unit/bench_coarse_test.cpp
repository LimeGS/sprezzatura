#define BENCH_TEST
#include "coarse.cpp"

void mutations(const SchwarzProblem& problem) {
    Json valid{{"backend", "cpu"}, {"precision", "float64"}, {"method", "multiplicative-schwarz"},
               {"problem_sha256", problem.id}, {"nodes", problem.nodes}, {"rows", problem.rows},
               {"block_size", problem.width}, {"blocks", (problem.nodes + problem.width - 1) / problem.width},
               {"rtol", 1e-12}};
    problem.validate(valid);
    for (auto [key, value] : {std::pair{"backend", "cuda"}, {"precision", "float32"},
                              {"method", "jacobi-pcg"}, {"problem_sha256", "changed"}}) {
        auto bad = valid;
        bad[key] = value;
        bool rejected = false;
        try { problem.validate(bad); } catch (const std::runtime_error&) { rejected = true; }
        require(rejected, std::string("accepted drift in ") + key);
    }
}

int main() try {
    oracle::Fixture ramp("ramp");
    const auto problem = coarse_problem(ramp, 5);
    require(problem.id == "8ebb968b6fbc42d3c55b95e8d7f4d9dd37229483e2361b975ae6258df9e890c9" &&
            problem.id != oracle::sha(ramp.rows), "canonical problem drift");
    mutations(problem);
    mutations(row_storage);
    mutations(spill_scale);
    Json plane = {1.25, 1.75, 2.25, -.25, .25, .75, 5, 5.5, 6, 3.5, 4, 4.5};
    auto result = ramp.compare(plane);
    require(result.at("status") == "PASS" && result.at("energy") == 0 &&
            result.at("relative_residual") == 0, "incorrect ramp");
    plane[5] = .7501;
    require(ramp.compare(plane).at("status") == "FAIL", "incorrect ramp accepted");

    // Binary64 field and metrics from tools/oracles/oracle.py at c48d8c1.
    oracle::Fixture coupled("coupled");
    mutations(coarse_problem(coupled, 4));
    result = coupled.compare({1.25, -1.575183836527495, -2.4435014689326002, -3.364832382070451,
        -3.411026158306754, -4.223115970579342, .16985281314144127, .7747182372363749,
        .6486882240886009, -.8485428241601203, -.9870258150975706, -1.75});
    require(result.at("status") == "PASS" && result.at("energy") == 164.53134864715886 &&
            result.at("max") == 2.485199720204778e-16 && result.at("worst_zyx") == Json::array({0, 1, 2}) &&
            result.at("relative_residual") == 1.1899689183842804e-16 &&
            result.at("rms") == 1.1107393875182994e-16, "coupled oracle drift: " + result.dump());
} catch (const std::exception& e) {
    return fail(e);
}
