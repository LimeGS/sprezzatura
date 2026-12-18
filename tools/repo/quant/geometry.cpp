#include "study.hpp"
#include "wf/arrays.hpp"
#include <bit>
#include <cstring>
#include <fstream>
#include <numbers>
#include <numeric>

namespace quant {
namespace {
constexpr float support = -1.38629436f;
using Values = std::vector<double>;
using Point = std::array<double,3>;
using Node = std::array<float,10>;
using Nodes = std::vector<Node>;
struct Dice {
    size_t ref{}, test{}, common{};
    void add(bool a, bool b) { ref += a; test += b; common += a && b; }
    Json score() const { return ref+test ? Json(2.*common/(ref+test)) : Json(nullptr); }
};
double angle(Point a, Point b) {
    auto dot = [](Point u,Point v) { return std::inner_product(u.begin(),u.end(),v.begin(),0.); };
    const double norm = std::sqrt(dot(a,a))*std::sqrt(dot(b,b));
    return norm ? std::acos(std::min(1.,std::abs(dot(a,b))/norm))*180/std::numbers::pi : -1;
}
bool core(size_t i, size_t side, size_t border) {
    for (int d = 0; d < 3; ++d, i /= side)
        if (i%side < border || i%side >= side-border) return false;
    return true;
}
void validate(const Cube& c, Maps a) {
    require(a.size() == c.elements(), "map shape mismatch");
    for (float x : a) {
        if (!std::isfinite(x)) throw std::invalid_argument("nonfinite map");
        if (c.model == "qual" && !(x >= 0 && x <= 1)) throw std::invalid_argument("invalid probability");
    }
}
std::string worker(const Cube& c, const std::string& op, Maps maps) {
    require(!c.worker.empty() && c.border >= 8, "Qual needs a native ridge worker and border >= 8");
    Temp dir(std::filesystem::temp_directory_path());
    const auto src = dir.path/"maps", dst = dir.path/"out";
    std::ofstream file(src,std::ios::binary);
    file.exceptions(std::ios::badbit|std::ios::failbit);
    file.write(reinterpret_cast<const char*>(maps.data()),std::streamsize(maps.size_bytes()));
    file.close();
    run({c.worker.string(),op,c.device,std::to_string(c.side),std::to_string(c.border)},src,dst,Json::object());
    return std::string(Mapping(dst).view());
}
std::array<Nodes,2> ridge(const Cube& c, Maps a) {
    auto data = worker(c,"ridge",a);
    std::string_view raw(data);
    std::array<Nodes,2> families;
    for (auto& group : families) {
        uint32_t count;
        require(raw.size() >= sizeof(count), "short ridge count");
        std::memcpy(&count,raw.data(),sizeof(count));
        raw.remove_prefix(sizeof(count));
        require(count <= raw.size()/sizeof(Node), "short ridge payload");
        group.resize(count);
        if (count) std::memcpy(group.data(),raw.data(),count*sizeof(Node));
        raw.remove_prefix(count*sizeof(Node));
        for (const auto& node : group) for (auto x : node)
            if (!std::isfinite(x)) throw std::invalid_argument("nonfinite native ridge node");
    }
    require(raw.empty(),"invalid ridge payload size");
    return families;
}

// Balanced median splits keep exact nearest-neighbour queries bounded in storage.
template<class Sample> struct Tree {
    const std::vector<Sample>& nodes;
    std::vector<size_t> order;
    explicit Tree(const std::vector<Sample>& p) : nodes(p), order(p.size()) {
        std::iota(order.begin(),order.end(),0);
        split(0,order.size(),0);
    }
    void split(size_t l,size_t r,int d) {
        if (l == r) return;
        auto m = (l+r)/2;
        std::nth_element(order.begin()+l,order.begin()+m,order.begin()+r,
                         [&](size_t a,size_t b) { return nodes[a][d] < nodes[b][d]; });
        split(l,m,(d+1)%3);
        split(m+1,r,(d+1)%3);
    }
    using Match = std::pair<double,size_t>;
    Match query(const Sample& p) const {
        Match best{INFINITY,0};
        nearest(p,0,nodes.size(),0,best);
        return best;
    }
    void nearest(const Sample& p,size_t l,size_t r,int d,Match& best) const {
        if (l == r) return;
        const auto m = (l+r)/2, i = order[m];
        double squared = 0;
        for (int k = 0; k < 3; ++k) {
            const double delta = double(p[k])-nodes[i][k];
            squared += delta*delta;
        }
        best = std::min(best,Match{squared,i});
        const double delta = double(p[d])-nodes[i][d];
        nearest(p,delta < 0 ? l : m+1,delta < 0 ? m : r,(d+1)%3,best);
        if (delta*delta <= best.first)
            nearest(p,delta < 0 ? m+1 : l,delta < 0 ? r : m,(d+1)%3,best);
    }
};
Json nodes(const Nodes& a, const Nodes& b) {
    const auto count = std::max(a.size(),b.size());
    Json out{{"reference_nodes",a.size()},{"candidate_nodes",b.size()},
             {"count_change",std::abs(double(a.size())-b.size())/std::max<size_t>(1,a.size())},
             {"matched_nodes",0},{"unmatched_fraction",double(a.size()!=b.size())}};
    if (a.empty() || b.empty()) return out;
    std::array<std::vector<size_t>,2> indices;
    double median = 0, p95 = 0, axis = 0;
    size_t matches = 0;
    for (int direction : {0,1}) {
        const auto& x = direction ? b : a;
        const auto& y = direction ? a : b;
        Tree tree(y);
        Values distances, angles;
        for (size_t i = 0; i < x.size(); ++i) {
            const auto [d,j] = tree.query(x[i]);
            const auto& p = x[i];
            const auto& q = y[j];
            auto theta = angle({p[3],p[4],p[5]},{q[3],q[4],q[5]});
            require(theta >= 0,"undefined ridge direction");
            distances.push_back(std::sqrt(d));
            angles.push_back(theta);
            indices[direction].push_back(j);
            if (direction && d <= .25 && indices[0][j] == i) ++matches;
        }
        median = std::max(median,quantile(distances,.5));
        p95 = std::max(p95,quantile(distances,.95));
        axis = std::max(axis,quantile(angles,.5));
    }
    out.update({{"matched_nodes",matches},{"unmatched_fraction",double(count-matches)/count},
                {"median_samples",median},{"p95_samples",p95},{"axis_median_deg",axis}});
    return out;
}

// NumPy 2.4 reduces the entire contiguous float64 selection in aligned
// halves. Consume samples in mask order without allocating another volume.
template<class Next> auto pairwise(size_t n,Next& next) -> decltype(next()) {
    if (n > 128) {
        const auto half = n/16*8;
        const auto left = pairwise(half,next);
        return left + pairwise(n-half,next);
    }
    std::array<decltype(next()),8> lanes{};
    size_t i = 0;
    for (; i+8 <= n; i+=8)
        for (auto& lane : lanes) lane = lane + next();
    auto total = ((lanes[0]+lanes[1])+(lanes[2]+lanes[3]))
               + ((lanes[4]+lanes[5])+(lanes[6]+lanes[7]));
    for (; i<n; ++i) total = total + next();
    return total;
}
struct Errors {
    double phase,wrapped,gradient;
    Errors operator+(Errors other) const {
        return {phase+other.phase,wrapped+other.wrapped,gradient+other.gradient};
    }
};

enum class Region { core, full, edge };
Json winding(const Cube& c, Maps a, Maps b, Region region) {
    const size_t side = c.side, n = c.volume();
    const bool central = region == Region::core;
    const auto threshold = central ? 0.f : support;
    auto inside = [&](size_t i) { return region == Region::full || core(i,side,c.border) == central; };
    auto delta = [&](size_t i) { return double(b[n+i])-a[n+i]; };
    auto normal = [&](Maps m, size_t i) -> Point { return {m[2*n+i],m[3*n+i],m[4*n+i]}; };
    Dice dice;
    Values angles, offsets;
    size_t flips = 0, large = 0, edges = 0, jumps = 0;
    double peak = 0, changed = 0;
    for (size_t i=0; i<n; ++i) if (inside(i)) dice.add(a[i] >= threshold,b[i] >= threshold);
    size_t cursor = 0;
    auto next = [&] {
        while (cursor<n && (a[cursor] < threshold || !inside(cursor))) ++cursor;
        if (cursor == n) throw std::invalid_argument("changed Winding support");
        const size_t i = cursor++;
        const auto diff = delta(i), e = std::abs(diff);
        peak = std::max(peak,e);
        large += e > .5;
        if (std::nearbyint(a[n+i]) != std::nearbyint(b[n+i])) {
            ++flips;
            changed = std::max(changed,e);
        }
        const double theta = angle(normal(a,i),normal(b,i));
        if (theta >= 0) angles.push_back(theta);
        if (central) offsets.push_back(diff);
        double squared = 0;
        for (auto stride : {side*side,side,size_t(1)}) {
            auto coord = i/stride%side;
            if (coord+1 < side && inside(i+stride) && a[i+stride] >= threshold) {
                ++edges;
                jumps += std::abs(a[n+i+stride]-a[n+i]) <= .5 && std::abs(b[n+i+stride]-b[n+i]) > .5;
            }
            if (!central && side > 1) {
                // Keep gradients across the crop boundary; one-sided only at outer faces.
                auto left = coord ? i-stride : i, right = coord+1 < side ? i+stride : i;
                auto g = (delta(right)-delta(left)) / ((right-left)/stride);
                squared += g*g;
            }
        }
        return Errors{e,central ? std::abs(diff-std::nearbyint(diff)) : 0.,std::sqrt(squared)};
    };
    Json out{{"reference_voxels",dice.ref},{"band_dice",dice.score()}};
    if (!central) out["candidate_voxels"] = dice.test;
    if (!dice.ref) return out;
    const auto error = pairwise(dice.ref,next);
    out.update({{"level_change_fraction",double(flips)/dice.ref},{"phase_mae_turns",error.phase/dice.ref},
                {"undefined_normals",dice.ref-angles.size()},
                {"axis_median_deg",angles.empty() ? Json(nullptr) : Json(quantile(angles,.5))},
                {"axis_p95_deg",angles.empty() ? Json(nullptr) : Json(quantile(angles,.95))},
                {"new_jump_fraction",edges ? Json(double(jumps)/edges) : Json(nullptr)}});
    if (central) {
        const auto offset = std::nearbyint(quantile(offsets,.5));
        out["median_integer_offset"] = std::abs(offset) < 0x1p63 ? Json(int64_t(offset)) : Json(offset);
        for (auto& d : offsets) d = std::abs(d);
        out["phase_p95_turns"] = quantile(offsets,.95);
        out["wrapped_mae_turns"] = error.wrapped/dice.ref;
    } else {
        out.update({{"half_turn_exceedances",large},{"max_abs_turns",peak},{"level_changes",flips},
                    {"max_rounded_change_turns",changed},{"gradient_mae_turns_per_sample",error.gradient/dice.ref}});
    }
    return out;
}
} // namespace

size_t Cube::volume() const {
    require((model == "qual" || model == "winding") && side > 0 && side <= 512 &&
            border >= 0 && border <= (side-1)/2, "expected CZYX cube and nonempty core");
    return size_t(side)*side*side;
}
double quantile(Values& v, double q) {
    require(!v.empty() && q >= 0 && q <= 1,"invalid quantile");
    const auto x = (v.size()-1)*q;
    const auto k = size_t(x);
    std::nth_element(v.begin(),v.begin()+k,v.end());
    if (x == k) return v[k];
    const double lo = v[k], hi = *std::min_element(v.begin()+k+1,v.end()), t = x-k;
    return t < .5 ? lo+(hi-lo)*t : hi-(hi-lo)*(1-t);
}
double risk(const Cube& c, Maps a) {
    validate(c,a);
    size_t count = 0;
    const auto n = c.volume();
    double sum = 0;
    if (c.model == "qual") {
        if (!c.worker.empty()) {
            std::istringstream text(worker(c,"ridge-risk",a));
            double score;
            require(bool(text >> score) && (text >> std::ws).eof() && score >= 0 && score <= 1,"invalid ridge risk");
            return score;
        }
        for (size_t i = 0; i < 2*n; ++i) if (core(i%n,c.side,c.border)) {
            const double x = a[i];
            sum += 4*x*(1-x);
            ++count;
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            sum += std::abs(a[i]-support) <= .0625f;
            if (a[i] < support) continue;
            ++count;
            const double phase = a[n+i];
            sum += std::abs(phase-std::nearbyint(phase)) >= .48;
        }
    }
    return count ? std::nearbyint(std::min(1.,sum/count)*1e6)/1e6 : 1.;
}
Json defaults(const std::string& model) {
    if (model == "qual") return {{"min_dice",.995},{"max_probability_mae",.001},{"max_node_change",.005},
                                  {"max_unmatched",.005},{"max_node_median",.1},{"max_axis_median",.5}};
    require(model == "winding","invalid model");
    return {{"min_dice",.995},{"max_phase_mae",.005},{"max_gradient_mae",.005},{"max_level_change",.001},
            {"max_axis_median",.5},{"max_axis_p95",2.},{"max_discontinuity",.001}};
}
Json ridge_counts(const Cube& c,Maps maps) {
    auto families = ridge(c,maps);
    return Json::array({families[0].size(),families[1].size()});
}
Json metrics(const Cube& c,Maps a,Maps b) {
    if (c.model == "winding") {
        auto row = winding(c,a,b,Region::core);
        row.erase("axis_p95_deg");
        row.erase("new_jump_fraction");
        return row;
    }
    const size_t n = c.volume();
    const size_t width = c.side-2*c.border, count = 2*width*width*width;
    size_t cursor = 0, changed = 0;
    Dice dice[2];
    auto next = [&] {
        while (!core(cursor%n,c.side,c.border)) ++cursor;
        const size_t i = cursor++;
        changed += std::abs(std::nearbyint(a[i]*255)-std::nearbyint(b[i]*255)) > 1;
        dice[i/n].add(a[i] >= .5,b[i] >= .5);
        return std::abs(double(a[i])-b[i]);
    };
    const auto error = pairwise(count,next);
    return {{"probability_mae",error/count},{"byte_delta_gt_one_fraction",double(changed)/count},
            {"dice_by_family",Json::array({dice[0].score(),dice[1].score()})}};
}
Json geometry(const Cube& c, Maps a, Maps b, const Json& limits) {
    validate(c,a);
    validate(c,b);
    auto thresholds = defaults(c.model);
    require(limits.is_object(),"expected geometry limits object");
    for (const auto& [name,value] : limits.items()) {
        require(thresholds.contains(name) && value.is_number() && std::isfinite(value.get<double>()) &&
                value >= 0 && (name != "min_dice" || value <= 1), "unknown or invalid geometry limit");
        thresholds[name] = value;
    }
    Names violations;
    Json result;
    double penalty = 0;
    auto gate = [&](const std::string& name,const Json& sample,const std::string& suffix = "") {
        if (sample.is_null()) return;
        double value = sample, bound = thresholds.at(name);
        if (name == "min_dice") { value = 1-value; bound = 1-bound; }
        penalty = std::max(penalty,value/std::max(1e-12,bound));
        if (value > bound) violations.push_back(name+suffix);
    };
    if (c.model == "qual") {
        result = metrics(c,a,b);
        gate("max_probability_mae",result.at("probability_mae"));
        const auto ref = ridge(c,a), test = ridge(c,b);
        for (int i : {0,1}) {
            const auto suffix = "["+std::to_string(i)+"]";
            auto node = nodes(ref[i],test[i]);
            result["ridge"].push_back(node);
            gate("min_dice",result.at("dice_by_family").at(i),suffix);
            gate("max_node_change",node.at("count_change"),suffix);
            gate("max_unmatched",node.at("unmatched_fraction"),suffix);
            if (node.contains("median_samples")) {
                gate("max_node_median",node.at("median_samples"),suffix);
                gate("max_axis_median",node.at("axis_median_deg"),suffix);
            }
        }
    } else for (auto region : {Region::core,Region::full,Region::edge}) {
        if (region == Region::edge && !c.border) break;
        auto row = winding(c,a,b,region);
        std::string name = region == Region::core ? "" : region == Region::full ? "full" : "edge";
        if (name.empty()) result = row; else result[name] = row;
        std::string suffix = name.empty() ? "" : "["+name+"]";
        gate("min_dice",row.at("band_dice"),suffix);
        const double count = row.at("reference_voxels");
        if (!count) continue;
        const double missing = row.at("undefined_normals");
        if (missing) {
            violations.push_back("undefined_normals"+suffix);
            penalty = std::max(penalty,1+missing/count);
        }
        gate("max_phase_mae",row.at("phase_mae_turns"),suffix);
        if (!name.empty()) gate("max_gradient_mae",row.at("gradient_mae_turns_per_sample"),suffix);
        gate("max_level_change",row.at("level_change_fraction"),suffix);
        gate("max_axis_median",row.at("axis_median_deg"),suffix);
        gate("max_axis_p95",row.at("axis_p95_deg"),suffix);
        gate("max_discontinuity",row.at("new_jump_fraction"),suffix);
    }
    return {{"passed",violations.empty()},{"penalty",penalty},{"risk",risk(c,b)},
            {"risk_metric",c.model == "qual" ? "ridge-margin-v1" : "winding-margin-v1"},
            {"metrics",result},{"violations",violations}};
}

bool fallback(const Json& policy,double score) {
    if (!policy.contains("threshold") || !policy.at("threshold").is_number()) return true;
    double threshold = policy.at("threshold");
    return !(threshold >= 0 && threshold <= 1.000001 && score >= 0 && score <= 1 && score < threshold);
}
Json audit(const Json& policy,const Json& rows) {
    size_t failed = 0, misses = 0, retries = 0;
    for (const auto& row : rows) {
        const bool bad = !row.at("passed").get<bool>(), retry = fallback(policy,row.at("risk"));
        failed += bad;
        misses += bad && !retry;
        retries += retry;
    }
    return {{"windows",rows.size()},{"failed",failed},{"false_negatives",misses},
            {"false_negative_rate",failed ? Json(double(misses)/failed) : Json(nullptr)},
            {"fallback_count",retries},{"accepted_count",rows.size()-retries},
            {"fallback_fraction",rows.empty() ? Json(nullptr) : Json(double(retries)/rows.size())}};
}
Json fit_policy(const Json& rows,double allowed) {
    require(allowed >= 0 && allowed <= 1 && rows.is_array(),"invalid false negative budget or rows");
    Values failed;
    double peak = 0;
    Json metric;
    for (const auto& row : rows) {
        const double score = row.at("risk");
        require(score >= 0 && score <= 1,"invalid risk");
        peak = std::max(peak,score);
        if (!row.at("passed").get<bool>()) failed.push_back(score);
        auto kind = row.value("risk_metric",Json(nullptr));
        if (&row == &rows.front()) metric = kind;
        require(kind == metric,"cannot mix risk metrics");
    }
    std::sort(failed.begin(),failed.end());
    const auto index = size_t(allowed*failed.size());
    Json policy{{"max_false_negative",allowed},{"threshold",nullptr}};
    if (!rows.empty()) policy["threshold"] = index < failed.size() ? failed[index] : peak+.5e-6;
    if (!metric.is_null()) policy["metric"] = metric;
    policy["calibration"] = audit(policy,rows);
    return policy;
}

namespace {
using Points = std::vector<Point>;
using wf::flow::load_npz;
using wf::flow::npz_keys;
Point diff(const Point& a,const Point& b) {
    return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};
}
double norm(const Point& a) { return std::sqrt(std::inner_product(a.begin(),a.end(),a.begin(),0.)); }
Json distance(const Points& a,const Points& b) {
    Json out{{"reference_samples",a.size()},{"candidate_samples",b.size()},
             {"hausdorff_p95",nullptr},{"hausdorff_max",nullptr}};
    if (a.empty() || b.empty()) return out;
    double peak = 0, p95 = 0;
    for (bool reverse : {false,true}) {
        Tree tree(reverse ? a : b);
        Values distances;
        for (auto& p : reverse ? b : a) {
            double d = std::sqrt(tree.query(p).first);
            require(std::isfinite(d),"invalid point distance");
            peak = std::max(peak,d);
            distances.push_back(d);
        }
        p95 = std::max(p95,quantile(distances,.95));
    }
    out["hausdorff_p95"] = p95;
    out["hausdorff_max"] = peak;
    return out;
}

struct Traces {
    Points points;
    std::vector<size_t> labels;
    size_t count = 0;
    double length = 0;
    Json broken(const Traces& target) const {
        if (points.empty()) return nullptr;
        if (target.points.empty()) return 1.;
        Tree tree(target.points);
        auto previous = tree.query(points.front());
        size_t failures = 0;
        for (size_t i = 1; i < points.size(); ++i) {
            auto current = tree.query(points[i]);
            if (labels[i] == labels[i-1])
                failures += previous.first > 1 || current.first > 1 ||
                            target.labels[previous.second] != target.labels[current.second];
            previous = current;
        }
        return double(failures)/(points.size()-count);
    }
};
std::array<Traces,2> fibres(const Path& path) {
    Mapping file(path);
    auto raw = file.view();
    require(raw.starts_with("SPZFIBR1"),"expected a native fibres.bin file");
    raw.remove_prefix(8);
    auto word = [&] {
        uint32_t value = 0;
        for (int i = 0; i < 4; ++i) value |= uint32_t(uint8_t(raw[i])) << (8*i);
        raw.remove_prefix(4);
        return value;
    };
    std::array<Traces,2> groups;
    while (!raw.empty()) {
        require(raw.size() >= 5,"short fibre header");
        const auto family = uint8_t(raw.front());
        raw.remove_prefix(1);
        const auto count = word();
        require(family < 2 && count >= 2 && count <= raw.size()/12,"invalid fibre record");
        auto& group = groups[family];
        for (size_t i = 0; i < count; ++i) {
            Point p;
            for (double& x : p) {
                x = std::bit_cast<float>(word());
                require(std::isfinite(x),"nonfinite fibre");
            }
            if (i) group.length += norm(diff(p,group.points.back()));
            group.points.push_back(p);
            group.labels.push_back(group.count);
        }
        ++group.count;
    }
    return groups;
}
Json compare_traces(const Traces& a,const Traces& b) {
    auto out = distance(a.points,b.points);
    out.update({{"broken_link_fraction",a.broken(b)},{"merged_link_fraction",b.broken(a)},
                {"reference_length",a.length},{"candidate_length",b.length},
                {"reference_traces",a.count},{"candidate_traces",b.count},
                {"length_loss_fraction",a.length ? Json(std::max(0.,1-b.length/a.length)) : Json(nullptr)},
                {"excess_trace_fraction",a.count ? Json(std::max(0.,double(b.count)/a.count-1)) : Json(nullptr)}});
    return out;
}
Json field(const Path& ref,const Path& test) {
    using namespace wf::flow;
    const auto shape = array_shape(ref);
    require(shape.size() == 3 && shape == array_shape(test),"expected equal ZYX field grids");
    size_t common = 0, changed = 0, lost = 0, gained = 0, large = 0;
    double peak = 0, rounded = 0;
    Sum sum;
    for (size_t z = 0; z < shape[0]; ++z) {
        Shape lo{z,0,0}, hi{z+1,shape[1],shape[2]};
        auto a = load_crop(ref,lo,hi), b = load_crop(test,lo,hi);
        for (size_t i = 0; i < a.data.size(); ++i) {
            auto x = a.data[i], y = b.data[i];
            if (!std::isfinite(x)) { gained += std::isfinite(y); continue; }
            if (!std::isfinite(y)) { ++lost; continue; }
            ++common;
            const auto error = std::abs(x-y);
            peak = std::max(peak,error);
            sum += error;
            large += error > .5;
            if (std::nearbyint(x) != std::nearbyint(y)) {
                ++changed;
                rounded = std::max(rounded,error);
            }
        }
    }
    require(std::isfinite(sum.value()),"nonfinite field error");
    return {{"common_voxels",common},{"level_changes",changed},{"half_turn_exceedances",large},
            {"lost_voxels",lost},{"gained_voxels",gained},{"max_abs_turns",common ? Json(peak) : Json(nullptr)},
            {"max_rounded_change_turns",changed ? Json(rounded) : Json(nullptr)},
            {"mae_turns",common ? Json(sum.value()/common) : Json(nullptr)},
            {"level_change_fraction",common ? Json(double(changed)/common) : Json(nullptr)}};
}
Point point(const Values& data,size_t i,size_t dim) {
    Point p{};
    for (size_t k = 0; k < dim; ++k) {
        p[k] = data[dim*i+k];
        require(std::isfinite(p[k]),"invalid coordinates");
    }
    return p;
}
struct Mesh {
    Points points;
    Json topology;
    double area = 0;
    Mesh(const Path& path,bool uv) {
        const auto xyz = load_npz(path,uv ? "uv" : "vertices_xyz"), faces = load_npz(path,"faces");
        const size_t dim = uv ? 2 : 3;
        require(xyz.shape.size() == 2 && xyz.shape[1] == dim && faces.shape.size() == 2 &&
                faces.shape[1] == 3 && !faces.data.empty() && faces.dtype.find_first_of("iu") != std::string::npos,
                "invalid mesh");
        for (size_t i = 0; i < xyz.shape[0]; ++i) points.push_back(point(xyz.data,i,dim));
        for (double i : faces.data) require(i >= 0 && i < points.size(),"invalid mesh index");
        std::map<std::pair<size_t,size_t>,size_t> edges;
        size_t zero = 0, negative = 0, boundary = 0, nonmanifold = 0;
        for (size_t i = 0; i < faces.data.size(); i += 3) {
            auto idx = [&](size_t k) { return size_t(faces.data[i+k]); };
            for (size_t k = 0; k < 3; ++k) ++edges[std::minmax(idx(k),idx((k+1)%3))];
            auto a = diff(points[idx(1)],points[idx(0)]), b = diff(points[idx(2)],points[idx(0)]);
            Point cross{a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
            const auto value = (uv ? std::abs(cross[2]) : norm(cross))/2;
            zero += value == 0;
            negative += cross[2] < 0;
            area += value;
        }
        require(std::isfinite(area),"nonfinite mesh area");
        for (const auto& [edge,count] : edges) {
            boundary += count == 1;
            nonmanifold += count > 2;
        }
        topology = {{"vertices",points.size()},{"faces",faces.shape[0]},{"edges",edges.size()},
                    {"euler",int64_t(points.size())-int64_t(edges.size())+int64_t(faces.shape[0])},
                    {"boundary_edges",boundary},{"nonmanifold_edges",nonmanifold},{"zero_area_faces",zero}};
        if (uv) topology["negative_orientation_faces"] = negative;
    }
};
Json grid(const Path& ref,const Path& test) {
    const auto left = npz_keys(ref), right = npz_keys(test);
    for (auto key : {"uv_origin","pitch"}) {
        if (std::find(left.begin(),left.end(),key) == left.end() &&
            std::find(right.begin(),right.end(),key) == right.end()) continue;
        auto a = load_npz(ref,key), b = load_npz(test,key);
        require(a.shape == b.shape && a.data == b.data,"surface grid alignment differs");
    }
    auto a = load_npz(ref,"points_xyz"), b = load_npz(test,"points_xyz");
    auto u = load_npz(ref,"valid"), v = load_npz(test,"valid");
    auto shape = u.shape;
    shape.push_back(3);
    require(u.shape.size() == 2 && u.shape == v.shape && a.shape == b.shape && a.shape == shape,
            "expected aligned grid.npz rasters");
    Points x, y;
    Values paired;
    Dice dice;
    for (size_t i = 0; i < u.data.size(); ++i) {
        dice.add(u.data[i] != 0,v.data[i] != 0);
        if (u.data[i]) x.push_back(point(a.data,i,3));
        if (v.data[i]) y.push_back(point(b.data,i,3));
        if (u.data[i] && v.data[i]) paired.push_back(norm(diff(x.back(),y.back())));
    }
    auto out = distance(x,y);
    out.update({{"coverage_dice",dice.score()},
                {"paired_median",paired.empty() ? Json(nullptr) : Json(quantile(paired,.5))},
                {"paired_p95",paired.empty() ? Json(nullptr) : Json(quantile(paired,.95))}});
    return out;
}
} // namespace

Json products(const std::string& kind,const Path& ref,const Path& test) {
    if (kind == "field") return field(ref,test);
    if (kind == "grid") return grid(ref,test);
    if (kind == "fibres") {
        auto a = fibres(ref), b = fibres(test);
        return {{"families",Json::array({compare_traces(a[0],b[0]),compare_traces(a[1],b[1])})}};
    }
    require(kind == "mesh" || kind == "uv","unknown product");
    Mesh a(ref,kind == "uv"), b(test,kind == "uv");
    auto out = distance(a.points,b.points);
    out.update({{"reference_topology",a.topology},{"candidate_topology",b.topology},
                {"reference_area",a.area},{"candidate_area",b.area},{"topology_counts_equal",a.topology == b.topology}});
    return out;
}
} // namespace quant
