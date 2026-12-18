#define BENCH_TEST
#include "coarse.cpp"

int main() try {
    auto root = fs::canonical("tests/fixtures/oracle");
    Oracle ramp(root / "ramp.json", root / "ramp.rows", false);
    Json plane = {1.25, 1.75, 2.25, -.25, .25, .75, 5, 5.5, 6, 3.5, 4, 4.5};
    auto result = ramp.compare(plane);
    require(result.at("status") == "PASS" && result.at("energy") == 0 &&
            result.at("relative_residual") == 0, "incorrect ramp");
    plane[5] = .7501;
    require(ramp.compare(plane).at("status") == "FAIL", "incorrect ramp accepted");

    // Binary64 field and metrics from tools/oracles/oracle.py at c48d8c1.
    Oracle coupled(root / "coupled.json", root / "coupled.rows", true);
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
