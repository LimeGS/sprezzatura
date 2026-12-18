#include "study.hpp"

namespace quant {
namespace {
constexpr std::array targets{1.25, 1.5, 1.8};

double saved(const Json& layer, const std::string& fmt) {
    require(fmt == "fp8" || fmt == "nvfp4","unknown packed format");
    auto shape = layer.at("shape").get<std::vector<size_t>>();
    if (shape.size() != 2 && shape.size() != 5) return 0;
    size_t k = 1;
    for (size_t i = 1; i < shape.size(); ++i) {
        require(shape[i] && shape[i] <= SIZE_MAX/k, "invalid shape");
        k *= shape[i];
    }
    const auto params = layer.at("params").get<size_t>(), macs = layer.at("macs").get<size_t>();
    if (!params || shape[0]%8 || shape[0] > SIZE_MAX/k || shape[0]*k != params ||
        (fmt == "fp8" ? k%16 != 0 : k%32 != 0 || k != shape[1])) return 0;
    require(macs && macs%params == 0, "invalid output row count");
    const double rows = double(macs/params);
    const auto tile = std::min(8192., std::ceil(rows/128)*128);
    const auto padded = std::ceil(rows/tile)*tile;
    return layer.at("cost_ms").get<double>() * std::max(0., 1.-padded/((fmt == "fp8" ? 2 : 4)*rows));
}
Json rule(const std::string& fmt) { return {{"weights", fmt}, {"activations", fmt}}; }
} // namespace

std::vector<Choice> choices(const Json& inventory, const std::vector<Pair>& pairs) {
    std::vector<Choice> out;
    for (const auto& [name, layer] : inventory.items()) {
        require(positive(layer.value("cost_ms", 0.)), "missing or invalid BF16 timing for " + name);
        for (const auto& [w, a] : pairs) {
            require(w == a,"incompatible packed operands");
            const auto gain = saved(layer, w);
            if (gain > 0) out.emplace_back(name, w, gain);
        }
    }
    std::sort(out.begin(), out.end(), [](const Choice& a, const Choice& b) {
        if (std::get<2>(a) == std::get<2>(b)) return a < b;
        return std::get<2>(a) > std::get<2>(b);
    });
    return out;
}

double total_cost(const Json& inventory) {
    Sum sum;
    for (const auto& layer : inventory) {
        const double time = layer.at("cost_ms");
        require(positive(time), "invalid layer time");
        sum += time;
    }
    require(std::isfinite(sum.value()),"invalid total layer time");
    return sum.value();
}
Json cost_model(const Json& inventory, const Json& layers, double reference_ms, double retry) {
    require(positive(reference_ms) && retry >= 0 && retry <= 1, "invalid reference latency or retries");
    Sum gain;
    for (const auto& [name, cfg] : layers.items()) {
        require(cfg.contains("activations") && cfg.at("weights") == cfg.at("activations"),"incompatible packed operands");
        gain += saved(inventory.at(name), cfg.at("weights"));
    }
    const double fraction = gain.value()/std::max(total_cost(inventory), reference_ms);
    return {{"reference_ms", reference_ms}, {"modeled_fraction_saved", fraction},
            {"modeled_speedup", 1/(1-fraction+retry)}};
}

void propose(const std::vector<Choice>& options, double total, const Json& history, const Json& probes,
             const Json& smooth, const Trial& trial, size_t budget) {
    std::vector<Json> plans;
    std::map<Pair, double> gains;
    for (bool fp8 : {true, false}) {
        size_t target = 0;
        double gain = 0;
        Json plan = Json::object();
        for (const auto& [name, fmt, benefit] : options) {
            gains[{name,fmt}] = benefit;
            if ((fp8 && fmt != "fp8") || plan.contains(name)) continue;
            plan[name] = rule(fmt);
            gain += benefit;
            if (target < targets.size() && gain/total >= 1-1/targets[target]) {
                plans.push_back(plan);
                while (target < targets.size() && gain/total >= 1-1/targets[target]) ++target;
            }
        }
        if (!plan.empty()) plans.push_back(plan);
    }
    auto rank = [&] {
        return priorities(probes, history, [&](const auto& name, const Json& cfg) {
            if (cfg.at("weights") != cfg.at("activations") ||
                cfg.size() != 2 + cfg.count("smoothquant_alpha")) return -1.;
            auto it = gains.find({name, cfg.at("weights").get<std::string>()});
            return it == gains.end() ? -1. : it->second;
        });
    };
    const auto initial = rank();
    const auto passing = prefix(initial, initial.size()).size();
    if (passing) trial("recheck", prefix(initial, 1));
    for (const auto& plan : plans) trial("coverage", plan);
    for (auto size = passing; size > 1; size /= 2) trial("joint", prefix(initial, size));
    for (size_t i = 0; i < options.size() && history.size() < budget; ++i) {
        const auto& [name, fmt, gain] = options[i];
        auto cfg = rule(fmt);
        trial("isolated", {{name, cfg}});
        if ((i+1)%3 && i+1 < options.size()) continue;
        auto order = rank();
        if (!smooth.empty() && !order.empty()) {
            order.front().config.update(smooth);
            trial("smooth", {{order.front().name, order.front().config}});
            order = rank();
        }
        for (auto n = prefix(order, order.size()).size(); n; n /= 2) trial("joint", prefix(order, n));
        if (!order.empty() && !order.back().score.first) {
            auto pruned = plans.front();
            for (const auto& item : order) if (!item.score.first) pruned.erase(item.name);
            trial("pruned", pruned);
        }
        if (!smooth.empty()) {
            cfg.update(smooth);
            trial("smooth", {{name, cfg}});
        }
    }
}

Json frontier(const Json& trials) {
    bool measured = false, retries = false;
    Json points = Json::array(), best = Json::array();
    for (size_t i = 0; i < trials.size(); ++i) {
        const auto& row = trials.at(i);
        const auto& cost = row.at("cost");
        const auto& result = row.at("result");
        measured |= cost.contains("measured_speedup");
        retries |= result.value("retry_fraction", 0.) != 0;
        if (result.value("unsupported", false)) continue;
        points.push_back({{"trial", i}, {"layers", row.at("layers").size()},
                          {"speedup", cost.value("measured_speedup", cost.at("modeled_speedup"))},
                          {"penalty", result.at("penalty")}, {"passed", result.at("passed")}});
    }
    Json minima;
    for (auto target : targets) {
        Json pick;
        for (const auto& p : points) if (p.at("speedup") >= target &&
            (pick.is_null() || p.at("penalty") < pick.at("penalty"))) pick = p;
        minima[Json(target).dump()] = pick;
    }
    std::stable_sort(points.begin(), points.end(), [](const Json& a, const Json& b) {
        return a.at("speedup") == b.at("speedup") ? a.at("penalty") < b.at("penalty")
                                                 : a.at("speedup") > b.at("speedup");
    });
    for (const auto& p : points) if (best.empty() || p.at("penalty") < best.back().at("penalty"))
        best.push_back(p);
    return {{"speed_source", !measured ? "modeled" : retries ? "packed_with_estimated_retries" : "packed"},
            {"frontier", best}, {"lowest_error_at_speed", minima}};
}
} // namespace quant
