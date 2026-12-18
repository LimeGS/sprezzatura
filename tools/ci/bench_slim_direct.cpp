#include "direct_slim.hpp"

#include <cmath>

namespace slim {
Json bounds(const std::vector<Json>& samples) {
    require(!samples.empty(), "empty timing series");
    const auto fields = timings({});
    for (const auto& row : samples) {
        for (auto& [key, value] : fields.items()) {
            require(oracle::number(row.at(key)) >= 0, "invalid timing");
        }
        const double setup = row.at("setup_s"), loop = row.at("iteration_s");
        require(setup > 0 && loop > 0 && setup + loop <= row.at("seconds").get<double>() &&
                row.at("host_setup_s").get<double>() + row.at("compile_s").get<double>() <= setup &&
                row.at("assembly_s").get<double>() + row.at("factor_s").get<double>() +
                    row.at("search_s").get<double>() <= loop, "overlapping or inconsistent SLIM timers");
    }
    auto median = [&](const string& phase) {
        Values residuals;
        for (const auto& row : samples) {
            const double elapsed = row.at("seconds");
            residuals.push_back(elapsed - (phase.empty() ? 0. : row.at(phase).get<double>()));
        }
        std::sort(residuals.begin(), residuals.end());
        const size_t n = residuals.size();
        return (residuals[n/2] + residuals[(n-1)/2])/2;
    };
    const double elapsed = median("");
    Json ceilings;
    for (auto& [key, value] : fields.items()) {
        if (key == "seconds") continue;
        const double residual = median(key);
        require(residual > 0 && std::isfinite(elapsed/residual), "invalid phase bound");
        ceilings[key] = elapsed/residual;
    }
    return {{"median_s", elapsed}, {"target_s", elapsed/10},
            {"ceiling_if_only_this_phase_changes", ceilings}};
}

Json measure(const Case& mesh, Solve candidate, Solve baseline) {
    const auto inputs = mesh.hashes();
    Result reference;
    Json first, stats, metrics;
    std::map<string, std::vector<Json>> samples;
    for (int repetition = 0; repetition < 13; ++repetition) {
        for (int i = 0; i < (baseline ? 2 : 1); ++i) {
            const bool old = baseline && (i != repetition%2);
            const string key = old ? "baseline" : "candidate";
            auto result = solve(old ? baseline : candidate, mesh);
            require(mesh.hashes() == inputs, "input mutation");
            counters(mesh, result);
            if (reference.uv.empty()) {
                metrics = quality(mesh, result);
                reference = result;
            }
            same_result(reference, result);
            if (!repetition) first[key] = timings(result.report);
            else samples[key].push_back(timings(result.report));
        }
    }
    for (const auto& [key, rows] : samples) stats[key] = bounds(rows);
    Json report{{"name", mesh.name}, {"input_sha256", inputs}, {"faces", mesh.nf()},
                {"limit", mesh.limit}, {"rtol", mesh.tolerance}, {"quality", metrics},
                {"first_call", first}, {"samples", samples}, {"stats", stats}};
    if (baseline) {
        report["ratio_of_medians"] = stats["baseline"]["median_s"].get<double>() /
                                     stats["candidate"]["median_s"].get<double>();
        for (size_t i = 0; i < samples["baseline"].size(); ++i)
            report["paired_ratios"].push_back(samples["baseline"][i]["seconds"].get<double>() /
                                              samples["candidate"][i]["seconds"].get<double>());
    }
    return report;
}
} // namespace slim
