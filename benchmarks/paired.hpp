#pragma once

#include "bench.hpp"
#include <random>
#include <sched.h>

namespace bench {
inline constexpr int replicates = 10000;
inline const Json policy{
    {"bootstrap", "percentile; linear interpolation on (n-1)*p; resample pair indices"},
    {"replicates", replicates}, {"min_pairs", 10}, {"min_warmup_pairs", 2},
    {"max_median_q", 0.95}, {"min_speed_lower_exclusive", 1}, {"max_q_upper", 1.05}};

inline Json load_average() {
    std::array<double, 3> load{};
    require(getloadavg(load.data(), 3) == 3, "load average unavailable");
    return load;
}

inline Json host() {
    auto info = system_info();
    Json affinity = nullptr;
#ifdef __linux__
    cpu_set_t mask;
    require(!sched_getaffinity(0, sizeof mask, &mask), "cannot read CPU affinity");
    for (int i = 0; i < CPU_SETSIZE; ++i)
        if (CPU_ISSET(i, &mask)) affinity.push_back(i);
#endif
    return {{"platform", platform()}, {"machine", info.machine}, {"host", info.nodename},
            {"compiler", __VERSION__}, {"affinity", affinity},
            {"ram_bytes", sysconf(_SC_PHYS_PAGES) * sysconf(_SC_PAGE_SIZE)},
            {"backend", "cpu"}, {"cache", "warm; no global flush"}, {"temperature", nullptr},
            {"energy", nullptr},
            {"timing", "adapter process including publication plus independent verifier process, nanoseconds; harness integrity checks excluded"}};
}

// Reproduce the original integer-seeded MT19937 stream, including randrange rejection.
struct Seed {
    using result_type = uint32_t;
    uint64_t value;
    template<class It> void generate(It state, It end) const {
        const auto n = end - state;
        state[0] = 19650218u;
        for (auto i = 1; i < n; ++i)
            state[i] = 1812433253u * (state[i - 1] ^ (state[i - 1] >> 30)) + i;
        int i = 1;
        for (int k = 0; k < 2 * n - 1; ++k) {
            const uint32_t prev = state[i - 1];
            const int j = value > UINT32_MAX ? k % 2 : 0;
            uint32_t mixed = (prev ^ (prev >> 30)) * (k < n ? 1664525u : 1566083941u);
            state[i] = (state[i] ^ mixed) + (k < n ? uint32_t(value >> (32 * j)) + j : -i);
            if (++i == n) {
                state[0] = state[n - 1];
                i = 1;
            }
        }
        state[0] = 1u << 31;
    }
};

struct Arm {
    std::string stage;
    int pair;
    std::string role;
    std::string name() const { return stage + "-" + std::to_string(pair) + "-" + role; }
    Json record() const {
        return {{"stage", stage}, {"pair", pair}, {"role", role}, {"artifacts", name()}, {"status", "PASS"}};
    }
};

inline std::vector<Arm> schedule(const Json& spec) {
    Seed seed{spec.at("seed")};
    std::mt19937 rng(seed);
    std::vector<Arm> order;
    for (auto [stage, key] : {std::pair{"warmup", "warmups"}, {"sample", "pairs"}}) {
        const int count = spec.at(key);
        for (int start = 0; start < count; start += 2) {
            int first;
            do first = rng() >> 30; while (first >= 2);
            for (int offset : {0, 1})
                for (int arm : {0, 1})
                    order.push_back({stage, start + offset,
                                     (arm ^ offset) == first ? "reference" : "candidate"});
        }
    }
    return order;
}

using Values = std::vector<double>;
inline double median_sorted(const Values& v) {
    return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2;
}

inline Json distribution(Values v) {
    require(!v.empty(), "empty distribution");
    std::sort(v.begin(), v.end());
    auto at = [&](double p) {
        double x = (v.size() - 1) * p;
        auto lo = std::size_t(x);
        return v[lo] + (v[std::ceil(x)] - v[lo]) * (x - lo);
    };
    return {{"median", median_sorted(v)}, {"iqr", at(.75) - at(.25)},
            {"p95", v.size() >= 20 ? Json(at(.95)) : Json(nullptr)}, {"p025", at(.025)}, {"p975", at(.975)}};
}

inline Json summarize(const Json& spec, const Json& records) {
    const auto order = schedule(spec);
    require(records.is_array() && records.size() == order.size(), "incomplete schedule");
    auto failures = Json::array(), pairs = Json::array();
    int64_t reference = 0, candidate = 0;
    Values ratios;
    for (size_t i = 0; i < order.size(); ++i) {
        const auto& row = records[i];
        auto& arm = order[i];
        require(row.at("stage") == arm.stage && row.at("role") == arm.role && row.at("pair") == arm.pair,
                "incomplete schedule");
        if (row.at("status") != "PASS") {
            failures.push_back(row.at("artifacts"));
            continue;
        }
        if (arm.stage != "sample") continue;
        auto duration = row.at("run").at("elapsed_ns").get<int64_t>() +
                        row.at("check").at("elapsed_ns").get<int64_t>();
        require(duration > 0, "invalid duration");
        (arm.role == "reference" ? reference : candidate) = duration;
        if (i % 2 && records[i - 1].at("status") == "PASS") {
            double q = double(candidate) / reference;
            ratios.push_back(q);
            pairs.push_back({{"pair", arm.pair}, {"reference", reference}, {"candidate", candidate},
                             {"q", q}, {"s", 1 / q}, {"reduction_pct", 100 * (1 - q)}});
        }
    }
    Json result{{"case", spec.at("case")}, {"valid_pairs", pairs.size()}, {"failures", failures},
                {"pairs", pairs}, {"status", failures.empty() ? "INCONCLUSIVE" : "FAIL"}, {"promoted", false}};
    if (pairs.empty()) return result;
    auto& metrics = result["metrics"];
    for (auto key : {"reference", "candidate", "q", "s", "reduction_pct"}) {
        Values v;
        for (auto& pair : pairs) v.push_back(pair.at(key));
        metrics[key] = distribution(v);
    }
    Seed seed{spec.at("seed")};
    std::mt19937 rng(seed);
    Values qs, ss, draw(pairs.size());
    for (int i = 0; i < replicates; ++i) {
        for (auto& q : draw) {
            const double high = rng() >> 5, low = rng() >> 6;
            const double fraction = (high * 67108864. + low) / 9007199254740992.;
            q = ratios[size_t(fraction * ratios.size())];
        }
        std::sort(draw.begin(), draw.end());
        qs.push_back(median_sorted(draw));
        ss.push_back((1 / draw[(draw.size() - 1) / 2] + 1 / draw[draw.size() / 2]) / 2);
    }
    auto q = distribution(qs), s = distribution(ss);
    metrics["q"]["ci95"] = {q["p025"], q["p975"]};
    metrics["s"]["ci95"] = {s["p025"], s["p975"]};
    if (failures.empty() && pairs.size() >= policy.at("min_pairs") &&
        spec.at("warmups") >= policy.at("min_warmup_pairs")) {
        bool safe = q["p975"] <= policy.at("max_q_upper");
        bool faster = metrics["q"]["median"] <= policy.at("max_median_q") &&
                      s["p025"] > policy.at("min_speed_lower_exclusive");
        result["non_regression"] = safe;
        result["speed_gate"] = faster;
        if (safe && faster) result["status"] = "PASS";
    }
    return result;
}
} // namespace bench
