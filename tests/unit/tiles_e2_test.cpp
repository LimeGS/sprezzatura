#include "tiles_e2.hpp"

using namespace e2;

template<class F> void rejects(F fn, std::string_view message) {
    try {
        fn();
    } catch (const std::exception& e) {
        require(std::string_view(e.what()).find(message) != std::string_view::npos, e.what());
        return;
    }
    throw std::runtime_error("expected rejection: " + std::string(message));
}

void objective() {
    Values data, field, shifted;
    double expected = 0;
    for (int i = 0; i < 12; ++i) {
        data.push_back(i / 16.);
        field.push_back((7 - i % 5) / 8.);
        shifted.push_back(i / 4. - 1);
        expected += std::pow(field[i] - data[i], 2);
    }
    for (int step : {1, 3, 6})
        for (int i = 0; i < 12 - step; ++i) {
            if ((step == 1 && i % 3 == 2) || (step == 3 && i / 3 % 2 == 1)) continue;
            expected += std::pow(field[i + step] - field[i] + (step == 1 ? 1. / 16 : 0.), 2) / 4;
        }
    for (auto& seed : {Values(12), shifted}) {
        std::stringstream lines;
        rows(lines, {2, 2, 3}, data, seed, -1. / 16);
        std::string line;
        std::getline(lines, line);
        require(line == "WFROWS1 2 2 3 0 32", "incorrect header");
        int entries = 0;
        double energy = 0;
        while (std::getline(lines, line)) {
            std::istringstream row(line);
            double weight, target, value = 0, c;
            int terms, i;
            require(bool(row >> weight >> target >> terms), "missing row");
            for (int j = 0; j < terms; ++j) {
                require(bool(row >> i >> c), "missing term");
                value += (field.at(i) - seed.at(i)) * c;
            }
            require(!(row >> line), "extra terms");
            energy += weight * std::pow(value - target, 2);
            ++entries;
        }
        require(entries == 32 && energy == expected, "objective changed");
    }
    for (auto& seed : {Values{0}, Values{NAN, 0}, Values{0, INFINITY}})
        rejects([&] { rows(std::cout, {1, 1, 2}, {0, 0}, seed, 0); }, seed.size() == 1 ? "incomplete" : "nonfinite");
    Fixture fixture;
    std::stringstream problem;
    rows(problem, shape, fixture.data, Values(nodes), -1. / 16);
    require(sha256(problem) == "0406d27219af68fdd8e515c50897ef1bfa20f007c9387bcf4784fb8cc1e5c6c8", "objective drift");
}

void restart(const Path& root) {
    Strings names;
    for (int i = 0; i < 3; ++i) {
        std::stringstream text;
        text << "WFSCHWARZ1 96 problem " << i << '\n';
        names.push_back(sha256(text));
        write_new(root / names.back(), text.str());
    }
    write_new(root / "CURRENT", names.back());
    require(generations(root, "problem", 2) == names, "wrong generations");
    rejects([&] { generations(root, "changed", 2); }, "wrong checkpoint");
    std::ofstream(root / "CURRENT") << names[1];
    rejects([&] { generations(root, "problem", 2); }, "wrong committed");
    fs::remove(root / names[0]);
    rejects([&] { generations(root, "problem", 2); }, "incomplete");
    std::ofstream(root / names[1]) << "corrupt";
    rejects([&] { generations(root, "problem", 2); }, "digest");
}

void execution() {
    Json merge{{"status", "COMPLETE"}, {"last_stage", "field"},
               {"result", {{"method", "tile-merge"}, {"converged", nullptr}, {"pairs", 1},
                           {"anchors", {"coarse", "coarse"}}, {"signs", {1, -1}},
                           {"observed", nodes}, {"stored", nodes}}}};
    validate_merge(merge);
    merge["status"] = "PAUSED";
    rejects([&] { validate_merge(merge); }, "tile join");
    merge["status"] = "COMPLETE";
    merge["result"]["anchors"][1] = "planar_axis";
    rejects([&] { validate_merge(merge); }, "tile join");
    merge["result"].erase("anchors");
    rejects([&] { validate_merge(merge); }, "tile join");

    Json receipt{{"backend", "cpu"}, {"precision", "float64"}, {"problem_sha256", "original"},
                 {"nodes", 1200}, {"method", "multiplicative-schwarz"}, {"block_size", 96},
                 {"blocks", 13}, {"iterations", 4}};
    validate(receipt, "original", shape, 4);
    for (auto change : std::vector<Json>{
            {{"backend", "cuda"}}, {{"method", "jacobi-pcg"}}, {{"precision", "float32"}},
            {{"problem_sha256", "changed"}}, {{"nodes", 1199}}, {{"block_size", 97}}, {{"blocks", 12}},
            {{"coarse_factor", 2}}, {{"nodes", 1200.}}, {{"iterations", 4.}}, {{"iterations", 3}}}) {
        auto wrong = receipt;
        wrong.update(change);
        rejects([&] { validate(wrong, "original", shape, 4); }, "wrong");
    }
    receipt["iterations"] = true;
    rejects([&] { validate(receipt, "original", shape, 1); }, "wrong");
    receipt["iterations"] = 4;
    receipt["method"] = "jacobi-pcg";
    receipt["converged"] = false;
    rejects([&] { validate(receipt, "original", shape, 0); }, "did not converge");
}

int main(int, char** argv) try {
    objective();
    execution();
    auto path = (fs::canonical(argv[0]).parent_path() / "tiles-XXXXXX").string();
    require(mkdtemp(path.data()), "mkdtemp failed");
    restart(path);
    fs::remove_all(path);
} catch (const std::exception& e) {
    return fail(e);
}
