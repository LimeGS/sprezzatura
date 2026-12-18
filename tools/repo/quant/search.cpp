#include "study.hpp"
#include <set>
#include <sstream>

namespace quant {
namespace {
using namespace std::string_literals;
constexpr double min_clip = 0x1p-126;
using Grid = std::vector<Json>;
using Rank = std::array<double, 3>;
const Pair fp8{"fp8", "fp8"};
const std::map<std::string,double> bits{{"bf16",16}, {"fp8",8}, {"nvfp4",4.5}};

std::vector<Pair> formats(const Json& value, bool native) {
    Names names;
    if (value.is_string()) {
        std::istringstream in(value.get<std::string>());
        for (std::string name; std::getline(in, name, ',');) names.push_back(name);
        require(!value.get<std::string>().ends_with(','), "invalid format");
    } else names = value.get<Names>();
    std::set<std::string> allowed;
    for (auto name : names) {
        name.erase(0, name.find_first_not_of(" \t\n\r"));
        name.erase(name.find_last_not_of(" \t\n\r")+1);
        for (auto& c : name) c = char(std::tolower(static_cast<unsigned char>(c)));
        require(bits.contains(name), "invalid format");
        allowed.insert(name);
    }
    std::vector<Pair> pairs;
    for (auto f : {"fp8","nvfp4"}) if (allowed.contains(f)) pairs.emplace_back(f,f);
    require(!pairs.empty(), "select fp8, nvfp4 or both");
    if (!native) {
        if (pairs.size() == 2) pairs.emplace_back("nvfp4","fp8");
        for (auto f : {"fp8","nvfp4"}) if (allowed.contains(f)) pairs.emplace_back(f,"bf16");
    }
    return pairs;
}

Grid grid(const Json& request, bool sweep) {
    using Values = std::vector<double>;
    auto alphas = request.value("alphas", sweep ? Values{} : Values{0,.2,.4,.5,.6,.8,1});
    auto clips = request.value("clips", sweep ? Values{1} : Values{1,.995,.975});
    for (double a : alphas) require(a >= 0 && a <= 1, "invalid alpha");
    for (double c : clips) require(c >= min_clip && c <= 1, "invalid clip");
    Grid out{Json::object()};
    auto ordered = alphas;
    std::sort(ordered.begin(), ordered.end(), [](double x, double y) {
        return std::pair{std::abs(x-.5),x} < std::pair{std::abs(y-.5),y};
    });
    ordered.erase(std::unique(ordered.begin(), ordered.end()), ordered.end());
    for (double a : ordered) out.push_back({{"smoothquant_alpha",a}});
    for (double c : std::set<double,std::greater<>>(clips.begin(), clips.end())) if (c < 1) {
        out.push_back({{"activation_clip",c}});
        out.push_back({{"weight_clip",c}});
        out.push_back({{"activation_clip",c},{"weight_clip",c}});
        for (double a : alphas)
            out.push_back({{"smoothquant_alpha",a},{"activation_clip",c},{"weight_clip",c}});
    }
    return out;
}

Json fit_clips(const Json& layer) {
    Json result = Json::object();
    if (!layer.contains("input_histogram")) return result;
    const auto& hist = layer.at("input_histogram");
    require(hist.is_array() && hist.size() <= 4080, "invalid magnitude histogram");
    double total = 0, peak = 0;
    for (const auto& count : hist) {
        require(count.is_number_integer() && count >= 0, "invalid magnitude histogram");
        total += count.get<double>();
    }
    for (double x : layer.at("input_max")) peak = std::max(peak, x);
    if (!peak || !total) return result;
    std::vector<std::pair<double,double>> bins;
    double cumulative = 0;
    for (int i = 0; i < int(hist.size()); ++i) {
        double count = hist.at(i);
        if (!count) continue;
        int exponent = i/16;
        double unit = std::ldexp(1., std::max(1, exponent)-131)/peak;
        double lower = (i%16+(exponent ? 16 : 0))*unit;
        bins.emplace_back(i ? std::min(1., lower+unit/2) : 0., count);
        cumulative += count;
        for (auto [name, fraction] : {std::pair{"p999", .999}, {"p9999", .9999}})
            if (!result.contains(name) && cumulative >= total*fraction)
                result[name] = i ? std::min(1., lower+unit) : 1.;
    }
    double best = INFINITY;
    for (int i = 0; i <= 32; ++i) {
        const double clip = 1-i/64., scale = clip/448;
        double error = 0;
        for (auto [x,n] : bins) {
            double u = std::min(x/scale, 448.);
            double step = u ? std::ldexp(1.,std::max(-9,std::ilogb(u)-3)) : 1.;
            double diff = x-scale*step*std::nearbyint(u/step);
            error += n*(diff*diff);
        }
        if (error < best) { best = error; result["mse"] = clip; }
    }
    return result;
}

bool block(const std::string& n) { return n.starts_with("backbone.blocks."); }
bool fc2(const std::string& n) { return block(n) && n.ends_with(".mlp.fc2"); }
int stage(const std::string& n) { return std::stoi(n.substr(n.find('.', n.find('.')+1)+1)); }
bool eligible(const std::string& n, bool speed) {
    if (block(n) && (fc2(n) || n.ends_with(".attn.qkv") || n.ends_with(".mlp.fc1"))) return true;
    return speed && ((block(n) && n.ends_with(".attn.proj")) ||
        (n.starts_with("backbone.down_projection.") && (n.ends_with(".conv") || n.ends_with(".final_proj"))) ||
        (n.starts_with("decoder.") && (n.ends_with(".0") || n.ends_with(".first") ||
                                        n.ends_with(".second") || n.ends_with(".skip"))));
}
bool valid(const Json& layer, const Json& cfg) {
    const size_t channels = layer.at("input_max").size();
    if (cfg.contains("protected_channels")) {
        const auto& indices = cfg.at("protected_channels");
        std::set<size_t> seen;
        if (!indices.is_array() || indices.size() >= channels) return false;
        for (auto& i : indices)
            if (!i.is_number_integer() || i < 0 || i >= channels || !seen.insert(i.get<size_t>()).second)
                return false;
    }
    if (channels%16 && (cfg.at("weights") == "nvfp4" || cfg.at("activations") == "nvfp4")) return false;
    return cfg.at("activations") != "bf16" || !cfg.contains("activation_clip");
}
Json expand(const Json& inventory, Json layers) {
    for (auto& [name,cfg] : layers.items()) if (cfg.contains("smoothquant_alpha"))
        cfg["input_max"] = inventory.at(name).at("input_max");
    return layers;
}
Json control(const Json& layers) {
    Json result = Json::object();
    for (const auto& [name,cfg] : layers.items()) if (cfg.contains("smoothquant_alpha")) {
        result[name] = {{"weights","bf16"},{"activations","bf16"}};
        for (auto key : {"smoothquant_alpha","smoothquant_pow2","input_max","protected_channels"})
            if (cfg.contains(key)) result[name][key] = cfg.at(key);
    }
    return result;
}
Json protect(const Json& inventory, Json layers, size_t divisor) {
    bool changed = false;
    for (auto& [name,cfg] : layers.items()) {
        const auto& info = inventory.at(name);
        if (!info.contains("weight_max")) continue;
        const auto& x = info.at("input_max");
        std::vector<size_t> active;
        auto score = [&](size_t i) { return x.at(i).get<double>()*info.at("weight_max").at(i).get<double>(); };
        for (size_t i = 0; i < x.size(); ++i) if (score(i) > 0) active.push_back(i);
        if (active.size() <= 1) continue;
        std::stable_sort(active.begin(), active.end(), [&](auto a, auto b) { return score(a) > score(b); });
        active.resize(std::min(active.size()-1, (x.size()+divisor-1)/divisor));
        std::sort(active.begin(), active.end());
        cfg["protected_channels"] = active;
        changed = true;
    }
    return changed ? layers : Json::object();
}
Json cost(const Json& inv, const Json& layers) {
    double total = 0, macs = 0, saved = 0, work = 0;
    size_t selected = 0, protected_count = 0;
    for (const auto& layer : inv) {
        total += layer.at("params").get<double>();
        macs += layer.at("macs").get<double>();
    }
    for (const auto& [name,cfg] : layers.items()) {
        const auto& info = inv.at(name);
        const size_t channels = info.at("input_max").size(), params = info.at("params");
        const size_t retained = cfg.contains("protected_channels") ? cfg.at("protected_channels").size() : 0;
        const auto w = bits.at(cfg.at("weights")), a = bits.at(cfg.at("activations"));
        const double fraction = 1.-double(retained)/channels;
        protected_count += params/channels*retained;
        selected += params;
        saved += params*fraction*(16-w);
        work += info.at("macs").get<double>()*fraction*(1-std::max(w,a)/16);
    }
    return {{"selected_params",selected},{"protected_params",protected_count},
            {"weight_saving_fraction",saved/(16*total)},{"mac_proxy_saving_fraction",work/macs}};
}
Rank rank(const Json& c, const Json& result, const std::string& objective, double baseline) {
    double memory = c.at("weight_saving_fraction"), work = c.at("mac_proxy_saving_fraction");
    double quality = -result.at("penalty").get<double>();
    if (objective == "speed-quality") work = 1.-1./c.at("modeled_speedup").get<double>();
    if (baseline) {
        double latency = result.at("latency_ms");
        require(positive(latency), "invalid latency measurement");
        work = 1.-latency/baseline;
    }
    if (objective == "quality") return {quality,memory,work};
    if (objective == "memory") return {memory,quality,work};
    if (objective == "throughput" || objective == "speed-quality") return {work,quality,memory};
    return {(memory+work)/2,quality,work};
}
} // namespace

std::vector<Priority> priorities(const Json& probes, const Json& history, const Benefit& benefit) {
    std::vector<Priority> ranked;
    for (auto rows : {&probes,&history}) for (const auto& row : *rows) {
        const auto& layers = row.at("layers");
        if (layers.size() != 1) continue;
        const auto name = layers.begin().key();
        const auto& cfg = layers.begin().value();
        const double gain = benefit(name, cfg);
        if (gain < 0) continue;
        const auto& result = row.at("result");
        const double penalty = result.at("penalty");
        require(std::isfinite(penalty) && penalty >= 0, "invalid sensitivity penalty");
        Priority entry{name, cfg, {result.at("passed").get<bool>(),gain/(.01+penalty)}};
        auto found = std::find_if(ranked.begin(), ranked.end(), [&](const auto& r) { return r.name == name; });
        if (found == ranked.end()) ranked.push_back(entry);
        else if (entry.score > found->score) *found = entry;
    }
    std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a,const auto& b) { return a.score > b.score; });
    return ranked;
}
Json prefix(const std::vector<Priority>& order, size_t size) {
    Json out = Json::object();
    for (size_t i = 0; i < size && order[i].score.first; ++i) out[order[i].name] = order[i].config;
    return out;
}

Json search(const Json& request, const Evaluate& evaluate) {
    const auto& calibration = request.at("calibration");
    const bool winding = calibration.at("model") == "winding";
    const auto objective = request.value("objective", "balanced"s);
    const bool speed = objective == "speed-quality", native = request.value("native_only", false);
    const bool sweep = request.value("sensitivity", false);
    require(winding || calibration.at("model") == "qual", "invalid model");
    require(speed || objective == "memory" || objective == "balanced" || objective == "throughput" ||
            objective == "quality" || objective == "experimental" || objective == "reference", "invalid objective");
    const auto limit = request.value("budget", sweep ? Json(nullptr) : Json(32));
    require((sweep && limit.is_null()) || (limit.is_number_integer() && limit >= 0), "invalid budget");
    const size_t budget = limit.is_null() ? SIZE_MAX : limit.get<size_t>();
    const double baseline = request.contains("baseline_ms") ? request.at("baseline_ms").get<double>() : 0;
    require(!request.contains("baseline_ms") || positive(baseline), "invalid baseline");
    const double reference = request.value("reference_ms", 0.);
    const auto probes = request.value("sensitivity_history", Json::array());
    Json inv = Json::object();
    Names names, late;
    for (const auto& [name,info] : calibration.at("layers").items()) {
        if (winding && !eligible(name, speed)) continue;
        for (auto key : {"macs","params"})
            require(info.at(key).is_number_integer() && positive(info.at(key)), "invalid cost for "+name);
        for (auto key : {"input_max","weight_max"}) {
            if (key == "weight_max"s && !info.contains(key)) continue;
            const auto& v = info.at(key);
            const auto why = key == "input_max"s ? "invalid input maxima" : "invalid weight maxima";
            require(v.is_array() && !v.empty() && v.size() == info.at("shape").at(1), why);
            for (const auto& x : v) require(x.is_number() && x >= 0 && std::isfinite(x.get<double>()), why);
        }
        inv[name] = info;
        names.push_back(name);
        if (fc2(name)) late.push_back(name);
    }
    require(!names.empty(), "no eligible calibration layers");
    Json history = Json::array(), best = Json::object();
    if (!sweep && (!budget || objective == "reference")) return {{"layers",best},{"history",history}};
    auto pairs = formats(request.value("formats", Json("fp8,nvfp4")), native || speed);
    auto factors = grid(request, sweep);
    Json smooth = Json::object();
    for (const auto& f : factors) if (f.contains("smoothquant_alpha")) { smooth = f; break; }
    std::set<std::string> seen;
    Rank best_rank{};
    auto test = [&](const std::string& phase, const Json& candidate) {
        if (candidate.empty() || history.size() >= budget || (!sweep && !seen.insert(candidate.dump()).second)) return;
        auto result = evaluate(expand(inv, candidate));
        const double penalty = result.at("penalty");
        require(result.at("passed").is_boolean() && std::isfinite(penalty) && penalty >= 0, "invalid evaluation");
        auto c = cost(inv, candidate);
        if (speed && !sweep) {
            c.update(cost_model(inv,candidate,reference,result.value("retry_fraction",0.)));
            if (baseline && !result.value("unsupported",false)) {
                const double latency = result.at("latency_ms");
                require(positive(latency), "invalid latency measurement");
                c["measured_speedup"] = baseline/latency;
            }
        }
        history.push_back({{"phase",phase},{"layers",candidate},{"cost",c},{"result",result}});
        if (sweep || !result.at("passed").get<bool>()) return;
        auto order = rank(c,result,objective,baseline);
        if ((speed || objective == "balanced" || objective == "throughput") && order[0] <= 0) return;
        if (best.empty() || order > best_rank) { best = candidate; best_rank = order; }
    };
    auto finish = [&] {
        Json output{{"layers",expand(inv,best)}};
        if (!sweep) {
            if (speed) output["frontier"] = frontier(history);
            if (best.empty()) {
                double min = INFINITY;
                for (const auto& row : history) {
                    const auto& result = row.at("result");
                    if (!result.value("unsupported",false) && result.at("penalty") < min) {
                        output["rejected"] = expand(inv,row.at("layers"));
                        min = result.at("penalty");
                    }
                }
            }
            output["control"] = control(output.contains("rejected") ? output.at("rejected") : output.at("layers"));
        }
        output["history"] = std::move(history);
        return output;
    };
    auto plan = [&](const Names& group, const Pair& pair, Json cfg) {
        cfg["weights"] = pair.first;
        cfg["activations"] = pair.second;
        Json layers = Json::object();
        for (const auto& name : group) if (valid(inv.at(name),cfg)) layers[name] = cfg;
        return layers;
    };
    if (speed) {
        auto options = choices(inv,pairs);
        if (sweep) {
            for (auto& [name,fmt,gain] : options) {
                if (history.size() >= budget) break;
                test("sensitivity",plan({name},{fmt,fmt},Json::object()));
            }
        } else {
            require(positive(reference), "speed-quality requires a full BF16 forward time");
            double total = 0;
            for (auto& layer : inv) total += layer.at("cost_ms").get<double>();
            propose(options,std::max(reference,total),history,probes,smooth,test,budget);
        }
        return finish();
    }
    std::sort(late.begin(),late.end(),[](const auto& a, const auto& b) { return stage(a) < stage(b); });
    if (late.size() > 2) late.erase(late.begin(),late.end()-2);
    auto mac_order = names;
    std::stable_sort(mac_order.begin(),mac_order.end(),[&](const auto& a, const auto& b) {
        return inv.at(a).at("macs") > inv.at(b).at("macs");
    });
    auto probe = [&](const Grid& grid, size_t stop) {
        Names order(late.rbegin(),late.rend());
        for (auto& name : mac_order) if (std::find(late.begin(),late.end(),name) == late.end()) order.push_back(name);
        for (auto& f : grid) for (auto& pair : pairs) for (auto& name : order) {
            if (history.size() >= stop) return;
            test("sensitivity",plan({name},pair,f));
        }
    };
    if (sweep) { probe(factors,budget); return finish(); }
    std::vector<Names> groups;
    if (winding) {
        if (!late.empty()) groups.push_back(late);
        Names mlp;
        for (auto& n : names) if (n.find(".mlp.") != std::string::npos) mlp.push_back(n);
        if (!mlp.empty()) groups.push_back(mlp);
    } else for (int first : {4,6,3}) {
        Names group;
        for (auto& n : names) if (n.starts_with("encoder.stages.") && stage(n) >= first) group.push_back(n);
        if (!group.empty()) groups.push_back(group);
    }
    groups.push_back(names);
    auto& preferred = groups.front();
    auto& second = groups[groups.size() > 1 ? 1 : 0];
    const auto& pair = pairs.front();
    test("seed",plan(preferred,pair,{}));
    if (groups.size() > 1) test("seed",plan(second,pair,{}));
    if (factors.size() > 1) test("calibrated",plan(preferred,pair,factors[1]));
    const auto target = winding ? Names{preferred.back()} : second;
    if (winding) for (size_t i = 0; i < std::min<size_t>(2,preferred.size()); ++i)
        test("isolated",plan({preferred[preferred.size()-1-i]},pair,smooth));
    const auto calibrated = plan(target,pair,smooth);
    if (!native) test("protected",protect(inv,calibrated,64));
    if (!winding) test("isolated",plan({target.back()},pair,{}));
    if (groups.size() > 3) test("seed",plan(groups[2],pair,{}));
    else if (pairs.size() > 1) test("seed",plan(second,pairs[1],{}));
    if (!smooth.empty()) {
        test("calibrated",calibrated);
        smooth["smoothquant_pow2"] = true;
        test("pow2",plan(target,pair,smooth));
    }
    if (!native) test("protected",protect(inv,calibrated,16));
    if (winding) test("isolated",plan(target,pair,{}));
    if (probes.empty()) probe({Json::object()},history.size()+(budget-history.size())/3);
    const auto has = [&](const Pair& p) { return std::find(pairs.begin(),pairs.end(),p) != pairs.end(); };
    if (history.size() < budget && has(fp8) && (!request.contains("clips") || !request.at("clips").empty())) {
        Json fitted;
        for (auto& [name,info] : inv.items()) fitted[name] = fit_clips(info);
        for (auto key : {"mse","p999","p9999"}) {
            auto layers = plan(preferred,fp8,{});
            for (auto& name : preferred) {
                const double ratio = fitted.at(name).value(key,1.);
                if (ratio >= min_clip && ratio < 1) layers[name]["activation_clip"] = ratio;
            }
            test(key,layers);
        }
    }
    auto ranked = priorities(probes,history,[&](const std::string& name,const Json& cfg) {
        if (!inv.contains(name) || !has({cfg.at("weights"),cfg.at("activations")}) ||
            (native && (cfg.value("activation_scale","tensor"s) != "tensor" ||
                        (cfg.contains("protected_channels") && !cfg.at("protected_channels").empty()))) ||
            !valid(inv.at(name),cfg)) return -1.;
        auto c = cost(inv,{{name,cfg}});
        const double memory = c.at("weight_saving_fraction"), work = c.at("mac_proxy_saving_fraction");
        return objective == "throughput" ? work : objective == "memory" ? memory : memory+work;
    });
    auto passing = prefix(ranked,ranked.size());
    auto extend = [&](const std::string& phase,const Json& move) {
        if (move.empty()) return;
        auto merged = best;
        merged.update(move);
        test(phase,merged);
    };
    for (size_t size = passing.size(); size && history.size() < budget; size /= 2) {
        auto subset = prefix(ranked,size);
        test("joint",subset);
        extend("joint",subset);
    }
    Names order;
    for (auto& r : ranked) if (r.score.first) order.push_back(r.name);
    for (auto& name : mac_order) if (!passing.contains(name)) order.push_back(name);
    for (size_t i = 0; i < std::max(order.size(),factors.size()) && history.size() < budget; ++i) {
        if (i < factors.size()) {
            test("calibrated",plan(preferred,pair,factors[i]));
            test("calibrated",plan(names,pair,factors[i]));
        }
        if (i < order.size()) {
            for (auto& p : pairs) extend("local",plan({order[i]},p,{}));
            if (!native && winding && has(fp8))
                extend("token",plan({order[i]},fp8,{{"activation_scale","token"}}));
        }
    }
    return finish();
}
} // namespace quant
