// Independent dense fit for the in-memory merge. The archived CLI comparison
// additionally checks both stored readers, encoded payloads and module pins.
#include "exact.hpp"
#include "tile_phase.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace {
using namespace oracle;
constexpr int count = 9*9*128;

Q drift(int z, int y, int x) {
    return Q(1)/4 + Q(z-4)/1024 - Q(y-4)/512 + Q(2*x-127)/32768;
}

Vector basis(int z, int y, int x) {
    return {1, Q(z-4)/4, Q(y-4)/4, Q(2*x-79)/79,
            -1, Q(4-z)/4, Q(4-y)/4, Q(175-2*x)/79};
}

Vector fit() {
    Matrix normal(8, Vector(9));
    int samples = 0;
    for (int z = 0; z <= 8; z += 4)
        for (int y = 0; y <= 8; y += 4)
            for (int x = 48; x < 80; x += 4) {
                if (!z && !y && x == 48) continue;
                auto row = basis(z, y, x);
                row.push_back(2*drift(z, y, x));
                for (int i = 0; i < 8; ++i)
                    for (int j = 0; j <= 8; ++j) normal[i][j] += row[i]*row[j];
                ++samples;
            }
    require(samples == 71, "wrong sample count");
    for (int i = 0; i < 8; ++i)
        normal[i][i] += samples*(Q(1)/1000000000 + Q(i%4 != 0)/10);
    eliminate(normal);
    Vector coefficients;
    for (const auto& row : normal) coefficients.push_back(row.back());
    return coefficients;
}

Json metrics(Values errors) {
    const auto worst = std::max_element(errors.begin(), errors.end()) - errors.begin();
    double sum = 0;
    for (auto v : errors) sum += v*v;
    std::sort(errors.begin(), errors.end());
    auto percentile = [&](double q) {
        double pos = (count-1)*q;
        return std::lerp(errors[int(pos)], errors[int(pos)+1], pos-int(pos));
    };
    return {{"max", errors.back()}, {"worst_zyx", {worst/128/9, worst/128%9, worst%128}},
            {"rms", std::sqrt(sum/count)}, {"p50", percentile(0.5)}, {"p95", percentile(0.95)},
            {"p99", percentile(0.99)}, {"out_of_range", 0}};
}

Json check(const Json& r) {
    const Json shape = Json::array({9, 9, 128});
    require(r.at("shape") == shape && r.at("mask_shape") == shape &&
            r.at("stored_nodes") == count && r.at("observed_nodes") == count-1, "wrong support");
    require(r.at("signs") == Json::array({1, -1}) && r.at("frustrated") == 0 &&
            r.at("components") == 1 && r.at("anchors") == Json::array({"coarse", "coarse"}),
            "wrong component polarity or prior");
    require(r.at("pairs") == 1 && number(r.at("rms_after")) < number(r.at("rms_before")),
            "join did not improve the overlap");
    const auto field = numbers(r.at("field"), count), mask = numbers(r.at("mask"), count);
    const auto coefficients = fit();
    require(r.at("coefficients").is_array() && r.at("coefficients").size() == 2, "wrong tile count");
    Values actual;
    for (const auto& tile : r.at("coefficients")) {
        const auto row = numbers(tile, 4);
        actual.insert(actual.end(), row.begin(), row.end());
    }
    require(max_error(actual, coefficients) <= Q(1e-7), "affine fit differs");
    Values errors, seam;
    TilePhase phase;
    for (int i = 0; i < count; ++i) {
        const int z = i/128/9, y = i/128%9, x = i%128;
        const bool observed = !(z == 1 && y == 1 && x == 59);
        require(mask[i] == observed, "merged support changed");
        const auto row = basis(z, y, x);
        Q a = drift(z, y, x), b = -a;
        for (int k = 0; k < 4; ++k) {
            a -= row[k] * coefficients[k];
            b += row[k+4] * coefficients[k+4];
        }
        const Q t = Q(std::clamp(2*x - 95, 0, 64))/64;
        const Q expected = Q(17)/8 - Q(x)/16 + (1-t)*a + t*b;
        if (observed) phase.observe(x, double(expected));
        errors.push_back(double(abs(Q(field[i]) - expected)));
        require(errors.back() <= 3e-7, "blend differs from dense oracle");
        if (x >= 48 && x < 80) seam.push_back(double(abs(a-b)));
    }
    std::sort(seam.begin(), seam.end());
    const double p95 = seam[(95*seam.size()-1)/100];
    require(r.at("seams").is_array() && r.at("seams").size() == 1, "unexpected seam pairs");
    const auto& pair = r.at("seams").at(0);
    require(pair.at("first") == 0 && pair.at("second") == 1 && pair.at("nodes") == seam.size() &&
            pair.at("over_half_winding") == 0, "wrong seam coverage");
    const auto worst = number(pair.at("p95_abs_dW"));
    require(p95-1e-7 <= worst && worst <= p95+0.0010001 &&
            worst == number(r.at("worst_seam_p95_abs_dW")), "wrong seam p95");
    const auto levels = numbers(r.at("levels"), 8);
    const double offset = number(r.at("phase_offset"));
    phase.check(offset, levels);
    return {{"stored_nodes", count}, {"observed_nodes", count-1}, {"signs", r.at("signs")},
            {"coefficients", actual}, {"seams", r.at("seams")}, {"levels", levels},
            {"phase_offset", offset}, {"fit_error_turns", metrics(errors)}};
}
} // namespace

int main(int argc, char** argv) try {
    using namespace oracle;
    require(argc == 2, "usage: tiles_oracle tile_probe");
    const auto probe = fs::canonical(argv[1]).string();
    const auto receipt = Workspace().invoke({probe});
    const Json output{{"candidate", check(receipt)}, {"binary_sha256", sha(read(probe))},
                      {"status", "PASS"}, {"reference", "exact dense fit, in-memory merge"}};
    std::cout << output.dump() << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
