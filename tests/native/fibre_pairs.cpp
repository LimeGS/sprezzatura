// SPDX-License-Identifier: Apache-2.0
#include "wf/fibre_pairs.hpp"
#include "wf/arrays.hpp"
#include "wf/pipeline.hpp"

#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace wf::flow;
using Index = std::size_t;
constexpr Shape shape{8,8,24};
constexpr Geometry grid{{100,200,300},{9,9,9}};

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class F> void reject(F run) {
    try { run(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid fibre pairs accepted");
}

struct Pair { float a[3], b[3], weight; std::uint32_t tag; };

void write(const Path& path, const std::vector<Pair>& pairs, const char* magic = "SPZPAIR1",
           std::size_t cut = 0) {
    std::string bytes(magic, 8);
    for (const auto& p : pairs) {
        char record[32];
        std::memcpy(record, &p, 32);
        bytes.append(record, 32);
    }
    bytes.resize(bytes.size() - cut);
    std::ofstream(path, std::ios::binary | std::ios::trunc) << bytes;
}

// Source samples are 4.5 μm apart, so index (2,4,6) is grid node (1,2,3).
const std::vector<Pair> fixture{
    {{2,4,6},{6,4,6},1,0 | 2 << 8},       // row, node 625 to 627
    {{2,4,6},{6,4,6},.1F,0 | 2 << 8},     // weak
    {{2,4,6},{6,4,6},1,0 | 0 << 8},       // lag 0, not selected below
    {{2,4,6},{1000,4,6},1,0 | 2 << 8},    // outside the grid
    {{2,4,6},{2,4,6},1,0 | 2 << 8},       // one point
    {{2,4,6},{2,8,6},.5F,1 | 3 << 8},     // row, node 625 to 673
};

void rows(const Path& folder) {
    static_assert(sizeof(Pair) == 32);
    const auto path = folder / "pairs.bin";
    write(path, fixture);
    FibrePairOptions o;
    o.source_spacing = {4.5,4.5,4.5};
    o.source_origin = {100,200,300};
    o.lags = {2,3};
    FibrePairCounts counts;
    const auto c = fibre_pair_constraints(path, shape, grid, 250, o, &counts);
    check(c.weights.data == std::vector<double>{250,125}, "fibre pair weights");
    check(c.nodes.shape == std::vector<Index>{2,16} && c.targets.data == std::vector<double>{0,0} &&
          c.groups.data == std::vector<double>{-1,-1}, "fibre pair row layout");
    const Index base = (3*8+2)*24+1;
    for (Index row = 0; row < 2; ++row)
        for (Index k = 0; k < 16; ++k) {
            const double expected = k == 0 ? 1 : k == 8 ? -1 : 0;
            check(c.coefficients.data[row*16+k] == expected, "fibre pair coefficient");
        }
    check(c.nodes.data[0] == base && c.nodes.data[8] == base+2 && c.nodes.data[16] == base &&
          c.nodes.data[24] == base+48, "fibre pair nodes");
    check(counts.records == 6 && counts.rows == 2 && counts.weak == 1 && counts.lag == 1 &&
          counts.outside == 1 && counts.coincident == 1 && counts.unsupported == 0,
          "fibre pair counts");
    auto confirmed = o;
    confirmed.caller_confirms = true;
    const auto same = fibre_pair_constraints(path, shape, grid, 250, confirmed);
    check(same.nodes.data == c.nodes.data && same.coefficients.data == c.coefficients.data &&
          same.weights.data == c.weights.data, "caller confirmation changed the fibre pair rows");
    o.lags.clear();
    check(fibre_pair_constraints(path, shape, grid, 250, o).weights.data ==
          std::vector<double>{250,250,125}, "each fibre pair lag");
    Array mask{{8,8,24}, std::vector<double>(8*8*24, 1)};
    mask.data[base+48] = 0;
    o.support = &mask;
    check(fibre_pair_constraints(path, shape, grid, 250, o, &counts).weights.data ==
          std::vector<double>{250,250} && counts.unsupported == 1, "fibre pair support");
    o.support = nullptr;
    o.max_pairs = 2;
    reject([&] { fibre_pair_constraints(path, shape, grid, 250, o); });
    o.max_pairs = 3;
    // A batch above 4,096 records uses several threads. The rows keep the record order.
    std::vector<Pair> many;
    for (Index i = 0; i < 70000; ++i)
        many.push_back({{2,4,6},{float(4 + i % 40),4,6},1,0});
    write(path, many);
    o.max_pairs = 70000;
    const auto wide = fibre_pair_constraints(path, shape, grid, 1, o);
    check(wide.weights.data.size() == 70000, "fibre pair batch count");
    for (Index i = 0; i < 70000; i += 997) {
        const double x = 2 + (i % 40) / 2.0;
        check(wide.nodes.data[i*16+8] == double(base - 1 + Index(x)), "fibre pair batch order");
    }
}

void bad(const Path& folder) {
    const auto path = folder / "bad.bin";
    FibrePairOptions o;
    o.source_spacing = {4.5,4.5,4.5};
    o.source_origin = {100,200,300};
    auto read = [&] { fibre_pair_constraints(path, shape, grid, 250, o); };
    write(path, fixture, "SPZPAIR2");
    reject(read);
    write(path, fixture, "SPZPAIR1", 1);
    reject(read);
    for (auto pair : {Pair{{NAN,4,6},{6,4,6},1,0}, Pair{{2,4,6},{6,4,6},2,0},
                      Pair{{2,4,6},{6,4,6},1,2}, Pair{{2,4,6},{6,4,6},1,1U << 16}}) {
        write(path, {pair});
        reject(read);
    }
    write(path, fixture);
    read();
    o.source_spacing = {0,4.5,4.5};
    reject(read);
    o.source_spacing = {4.5,4.5,4.5};
    o.min_weight = 2;
    reject(read);
    o.min_weight = .2;
    reject([&] { fibre_pair_constraints(path, shape, grid, 0, o); });
}

void recipe(const Path& folder) {
    write(folder / "pairs.bin", fixture);
    auto doc = parse_json(R"({"schema":"sprezzatura-native-v1","frame":"test","calibration":"linear",
      "sheet_step":1,"grid":{"origin_xyz":[100,200,300],"spacing_xyz":[9,9,9],"shape_zyx":[8,8,24]},
      "observations":{"target":"g.npy","weights":"w.npy","observed":"m.npy"},
      "reference":"zero.npy","reference_weight":"w.npy",
      "fibres":{"fibre_pairs":"pairs.bin","spacing_um":[4.5,4.5,4.5],"origin_um":[100,200,300],
                "lags":[2,3]}})").object();
    const Index n = 8*8*24;
    Array target{{8,8,24,3}, std::vector<double>(3*n)};
    for (Index i = 0; i < n; ++i) target.data[i*3] = 1;
    save_array(folder / "g.npy", target);
    Array mask{{8,8,24}, std::vector<double>(n, 1)};
    save_array(folder / "w.npy", mask);
    save_array(folder / "m.npy", mask, "|b1");
    save_array(folder / "zero.npy", {{8,8,24}, std::vector<double>(n)});
    auto r = read_recipe(Json(doc), folder);
    auto obs = observe(r);
    check(constraints_for(r, obs.mask).weights.data == std::vector<double>{250,125},
          "fibre pair recipe rows");
    doc["fibres"] = parse_json(R"({"fibre_pairs":"pairs.bin"})");
    reject([&] { read_recipe(Json(doc), folder); });
}
} // namespace

int main() {
    const Path folder = std::filesystem::temp_directory_path() /
        ("wf-fibre-pairs-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(folder);
    rows(folder);
    bad(folder);
    recipe(folder);
    std::filesystem::remove_all(folder);
    std::cout << "fibre pair rows, counts, recipe and rejection fixtures passed\n";
}
