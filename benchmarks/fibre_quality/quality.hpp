#pragma once

#include "wf/json.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <functional>
#include <optional>
#include <stdexcept>

namespace fq {
using wf::flow::Json;
using wf::flow::Path;
using wf::flow::Vec;
using Row = Json::Object;
using Points = std::vector<Vec>;
using Values = std::vector<double>;
using Label = std::function<Values(const Points&)>;

inline void require(bool ok, const std::string& message) {
    if (!ok) throw std::invalid_argument(message);
}
Json number(double value);
template<std::integral T> Json number(T value) {
    return Json(Json::Number{std::to_string(value)});
}
inline Json rate(double n, double length) { return length ? number(1000 * n / length) : Json{}; }

inline Vec operator+(Vec a, Vec b) { return {a[0]+b[0], a[1]+b[1], a[2]+b[2]}; }
inline Vec operator-(Vec a, Vec b) { return {a[0]-b[0], a[1]-b[1], a[2]-b[2]}; }
inline Vec operator*(Vec a, double s) { return {a[0]*s, a[1]*s, a[2]*s}; }
inline double dot(Vec a, Vec b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
inline double norm(Vec a) { return std::sqrt(dot(a, a)); }
struct Curve {
    std::string id;
    Points xyz;
    std::string family = "unknown";
    std::optional<std::string> tree = {};
    int sheet = 0;
    double length() const;
};
using Curves = std::vector<Curve>;
using Tracers = std::vector<std::pair<std::string, Curves>>;
struct Frame {
    double scale = 1;
    Vec offset{};
    Vec operator()(Vec p) const { return p * scale + offset; }
};
Curves load_any(const Path&, Frame = {});
Curves clip(const Curves&, Vec lo, Vec hi);
Label field_label(const Path&, double sheet_step, Frame = {});
struct Projection { double time, distance; };
using Projector = std::function<Projection(Vec)>;
Projector load_fit(const Path&);
double median(Values&);
double pair_sum(const Values&);

struct Samples {
    Points xyz;
    Values arc;
};
Samples resample(const Points&, double step);
Row geometry(const Curves&, double voxel_um);

struct RefParams {
    double radius = 2, margin = 1, support = 8, restart = 10, step = 0.5;
};
Row score(const Curves&, const Curves&, RefParams = {});
double coverage(const Curves&, const Curves&, RefParams = {});
Curves matched_prefix(const Curves&, Curves, double target, RefParams = {});

struct SheetParams {
    double step = 1, window = 30, threshold = 0.5, drift_min_length = 100;
};
struct ConsensusParams {
    double sheet_spacing = 14, radius = 0, window = 0, step = 2;
    size_t min_common = 3;
    double cross_angle = 45;
};
std::vector<size_t> step_events(const Values&, const Values&, SheetParams = {});
Row score_labelled(const Curves&, const Label&, SheetParams = {});
Row consensus_shift(const Curves&, ConsensusParams = {}, size_t workers = 1);

struct Scene {
    int size = 200, sheets = 6;
    uint64_t seed = 0;
    double spacing = 14, lane = 10, warp = 6;
    double z0() const { return size / 2.0 - sheets * spacing / 2; }
    double warp_at(double x, double y) const;
    double z_of(int sheet, const std::string& family, Vec point) const;
    Label winding() const;
    Curves reference() const;
};
struct Synthetic {
    Tracers tracers;
    size_t jumps = 0, switches = 0;
};
Synthetic synth(const Scene&, double fraction = 0.25);
Row evaluate(const Tracers&, double voxel_um, const Curves* refs = nullptr,
             const Label& label = {}, std::string label_name = "", double spacing = 0,
             RefParams = {}, SheetParams = {}, size_t workers = 1);
std::string summary(const Row&);
void write(const Row&, const Path&);
} // namespace fq
