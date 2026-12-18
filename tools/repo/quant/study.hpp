#pragma once

#include <nlohmann/json.hpp>
#include <cmath>
#include <filesystem>
#include <functional>
#include <span>

namespace quant {
using Json = nlohmann::json;
using Path = std::filesystem::path;
using Maps = std::span<const float>;
using Evaluate = std::function<Json(const Json&)>;
using Names = std::vector<std::string>;
using Pair = std::pair<std::string, std::string>;
using Choice = std::tuple<std::string, std::string, double>;
using Trial = std::function<void(const std::string&, const Json&)>;
struct Priority {
    std::string name;
    Json config;
    std::pair<bool, double> score;
};
using Benefit = std::function<double(const std::string&, const Json&)>;
std::vector<Priority> priorities(const Json& probes, const Json& history, const Benefit&);
Json prefix(const std::vector<Priority>&, size_t size);

inline void require(bool ok, const std::string& why) {
    if (!ok) throw std::invalid_argument(why);
}
inline bool positive(double x) { return x > 0 && std::isfinite(x); }
// Neumaier summation, as in Python 3.12 sum(float), keeps small residuals at gates.
struct Sum {
    double high = 0, low = 0;
    void operator+=(double x) {
        const double next = high+x;
        low += std::abs(high) >= std::abs(x) ? (high-next)+x : (x-next)+high;
        high = next;
    }
    double value() const { return high+low; }
};
double total_cost(const Json& inventory);

class Mapping {
    size_t bytes;
    const void* data;
public:
    explicit Mapping(const Path&);
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    ~Mapping();
    Maps maps() const;
    std::string_view view() const { return {static_cast<const char*>(data), bytes}; }
};
std::string digest(std::string_view);
Json distill(const Path& profile, Maps teacher, Maps student, int rank = 1, int steps = 16);
Json search(const Json& request, const Evaluate& evaluate);
std::vector<Choice> choices(const Json& inventory, const std::vector<Pair>& pairs);
Json cost_model(const Json& inventory, const Json& layers, double reference_ms, double retry);
void propose(const std::vector<Choice>&, double total, const Json& history, const Json& probes,
             const Json& smooth, const Trial&, size_t budget);
Json frontier(const Json& trials);

struct Cube {
    std::string model;
    int side, border;
    Path worker;
    std::string device = "cpu";
    size_t volume() const;
    size_t elements() const { return volume() * (model == "qual" ? 2 : 5); }
};
double quantile(std::vector<double>&, double);
Json defaults(const std::string& model);
Json geometry(const Cube&, Maps a, Maps b, const Json& limits = Json::object());
Json products(const std::string& kind,const Path& reference,const Path& candidate);
double risk(const Cube&, Maps);
Json audit(const Json& policy, const Json& rows);
Json fit_policy(const Json& rows, double allowed = 0);
bool fallback(const Json& policy, double risk);
struct Temp {
    Path path;
    explicit Temp(const Path&);
    Temp(const Temp&) = delete;
    Temp& operator=(const Temp&) = delete;
    ~Temp();
};
std::string run(const Names& command, const Path& input, const Path& output, const Json& env);
Json bf16(const Names& args);
Json bench(const Names& args);
Json metrics(const Cube& c,Maps a,Maps b);
Json ridge_counts(const Cube& c,Maps maps);
} // namespace quant
