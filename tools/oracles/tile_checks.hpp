#pragma once

#include "common.hpp"

#include <cmath>

namespace oracle {
inline constexpr int tile_nodes = 9*9*128;

inline bool observed_node(int i) {
    return i != (9+1)*128 + 59;
}

// Stored and observed readers expose the same FP64 field on observed support.
inline void check_views(const Json& values, const Json& stored, const Json& observed, const Json& mask) {
    auto view = [](const Json& array, const char* type) -> const Json& {
        require(array.at("shape") == Json::array({9, 9, 128}) && array.at("dtype") == type &&
                array.at("data").is_array() && array.at("data").size() == tile_nodes,
                "wrong field shape or dtype");
        return array.at("data");
    };
    const auto& field = view(values, "float64");
    const auto& full = view(stored, "bool");
    const auto& partial = view(observed, "float64");
    const auto& support = view(mask, "bool");
    for (int i = 0; i < tile_nodes; ++i) {
        require(full[i] == true && support[i] == observed_node(i), "merged support changed");
        const double value = number(field[i]);
        if (observed_node(i)) require(number(partial[i]) == value, "observed values changed");
    }
}

inline void check_seam(const Json& pair, double worst, size_t count, double p95) {
    require(pair.at("nodes") == count && pair.at("over_half_winding") == 0, "wrong seam coverage");
    const auto actual = number(pair.at("p95_abs_dW"));
    require(p95-1e-7 <= actual && actual <= p95+0.0010001 && actual == worst, "wrong seam p95");
}

inline void check_seams(const Json& report, double worst, size_t count, double p95) {
    const auto& pairs = report.at("pairs");
    const char* key = "000-000-000|000-000-001";
    require(pairs.size() == 1 && pairs.contains(key), "unexpected seam pairs");
    require(number(report.at("worst_p95_abs_dW")) == worst, "inconsistent worst seam");
    check_seam(pairs.at(key), worst, count, p95);
}

inline void compare_tiles(const Json& before, const Json& after) {
    for (auto key : {"signs", "seams", "observed_nodes", "stored_nodes", "geometry", "payloads"})
        require(before.at(key) == after.at(key), std::string("changed ") + key);
    for (auto key : {"coefficients", "levels"}) {
        const auto& a = before.at(key);
        const auto b = numbers(after.at(key), a.size());
        require(a.is_array() && !a.empty(), "missing tile values");
        for (size_t i = 0; i < b.size(); ++i)
            require(std::abs(number(a[i]) - b[i]) <= 1e-7, std::string("changed ") + key);
    }
    require(std::abs(number(before.at("phase_offset")) - number(after.at("phase_offset"))) <= 1e-7,
            "changed phase offset");
}
} // namespace oracle
