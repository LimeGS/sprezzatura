#include "index.hpp"

#include <future>
#include <numbers>

// LP64 LAPACK, symmetric eigensystem as in numpy.linalg.eigh.
extern "C" void dsyevd_(const char*, const char*, const int*, double*, const int*,
                        double*, double*, const int*, int*, const int*, int*);

namespace fq {
namespace {
using Worst = std::vector<std::pair<size_t,std::string>>;
Json worst_ids(Worst worst) {
    std::sort(worst.begin(), worst.end(), std::greater<>());
    Json::List out;
    for (size_t i = 0; i < std::min<size_t>(10,worst.size()); ++i) out.emplace_back(worst[i].second);
    return Json(std::move(out));
}

double median(Values& values) {
    if (values.empty()) return NAN;
    auto mid = values.begin() + values.size()/2;
    std::nth_element(values.begin(), mid, values.end());
    return values.size()%2 ? *mid : (*std::max_element(values.begin(), mid) + *mid)/2;
}
} // namespace

std::vector<size_t> step_events(const Values& w, const Values& arc, SheetParams p) {
    const size_t n = w.size();
    if (n < 3) return {};
    Values scratch;
    for (size_t i = 1; i < n; ++i) scratch.push_back(arc[i]-arc[i-1]);
    const double step = median(scratch);
    const size_t half = static_cast<size_t>(std::clamp(std::nearbyint(p.window/(step ? step : 1)), 1.0, double(n)));
    auto window = [&](size_t a, size_t b) {
        scratch.clear();
        for (size_t i = a; i < b; ++i) if (!std::isnan(w[i])) scratch.push_back(w[i]);
        return median(scratch);
    };
    double peak = 0;
    std::vector<size_t> out;
    for (size_t i = 0; i < n; ++i) {
        const double before = window(i > half ? i-half : 0, i+1);
        const double after = window(i, std::min(i+half+1,n));
        const double change = std::abs(after-before);
        if (!(change > p.threshold && std::isfinite(before) && std::isfinite(after))) peak = 0;
        else if (change > peak) {
            if (!peak) out.push_back(i);
            else out.back() = i;
            peak = change;
        }
    }
    return out;
}

Row score_labelled(const Curves& curves, const Label& label, SheetParams p) {
    Worst worst;
    size_t jumps = 0;
    double length = 0, drift = 0, weight = 0;
    for (const auto& c : curves) {
        auto [xyz, arc] = resample(c.xyz, p.step);
        if (xyz.empty()) continue;
        auto w = label(xyz);
        require(w.size() == arc.size(), "label count differs from sample count");
        if (std::count_if(w.begin(),w.end(),[](double v){ return std::isfinite(v); }) < 2) continue;
        for (size_t i = 1; i < w.size(); ++i)
            if (std::isfinite(w[i-1]) && std::isfinite(w[i])) length += arc[i]-arc[i-1];
        auto cuts = step_events(w,arc,p);
        jumps += cuts.size();
        if (!cuts.empty()) worst.emplace_back(cuts.size(),c.id);
        cuts.push_back(w.size());
        size_t start = 0;
        for (size_t b : cuts) {
            const size_t a = start;
            start = b;
            if (a == b) continue;
            const double lo = a ? arc[a]+p.window : arc.front();
            const double hi = b < w.size() ? arc[b]-p.window : arc.back();
            // Online centred least squares on the jump-free part of this run.
            double x = 0, y = 0, xx = 0, xy = 0, first = 0, last = 0;
            size_t n = 0;
            for (size_t i = a; i < b; ++i) {
                if (arc[i] < lo || arc[i] > hi || !std::isfinite(w[i])) continue;
                if (!n++) first = arc[i];
                last = arc[i];
                const double dx = arc[i]-x;
                x += dx/n;
                y += (w[i]-y)/n;
                xx += dx*(arc[i]-x);
                xy += dx*(w[i]-y);
            }
            if (n < 3 || last-first < p.drift_min_length) continue;
            weight += last-first;
            drift += std::abs(xy/xx)*(last-first);
        }
    }
    return {{"sheet_jumps",number(jumps)}, {"labelled_length_vox",number(length)},
            {"sheet_jumps_per_1000_vox",rate(jumps,length)}, {"drift_wraps_per_1000_vox",rate(drift,weight)},
            {"curves_with_most_jumps",worst_ids(std::move(worst))}};
}

namespace {
Vec ortho(Vec v, Vec tangent, Vec fallback) {
    Vec u = v-tangent*dot(v,tangent);
    const double length = norm(u);
    return length > 1e-9 ? u*(1/length) : fallback;
}

Vec normal(double* tensor, Vec t) {
    constexpr int n = 3, lwork = 64, liwork = 32;
    double work[lwork], eigenvalues[n];
    int iwork[liwork], info;
    dsyevd_("V","L",&n,tensor,&n,eigenvalues,work,&lwork,iwork,&liwork,&info);
    require(info == 0, "crossing direction eigensolver failed");
    const double* a = tensor+6;
    Vec v{t[1]*a[2]-t[2]*a[1], t[2]*a[0]-t[0]*a[2], t[0]*a[1]-t[1]*a[0]};
    const double length = norm(v);
    return length >= 1e-6 ? v*(1/length) : Vec{};
}

// Parallel transport aligns signs and interpolates gaps from both ends.
void smooth(Points& base, std::span<const Vec> tangent, std::span<const double> arc) {
    const size_t n = base.size();
    std::vector<size_t> valid;
    for (size_t i = 0; i < n; ++i) if (base[i] != Vec{}) valid.push_back(i);
    if (valid.empty()) { base.clear(); return; }
    auto fwd = base;
    for (size_t i = valid.front(); i-- > 0;) fwd[i] = ortho(fwd[i+1],tangent[i],fwd[i+1]);
    for (size_t i = valid.front()+1; i < n; ++i) {
        Vec prev = ortho(fwd[i-1],tangent[i],fwd[i-1]);
        if (base[i] == Vec{}) fwd[i] = prev;
        else if (dot(base[i],prev) < 0) fwd[i] = base[i]*-1;
    }
    base = fwd;
    for (size_t k = 1; k < valid.size(); ++k) {
        const size_t a = valid[k-1], b = valid[k];
        Vec back = fwd[b];
        for (size_t i = b-1; i > a; --i) {
            back = ortho(back,tangent[i],back);
            const double u = (arc[i]-arc[a])/(arc[b]-arc[a]);
            base[i] = ortho(fwd[i]*(1-u)+back*u,tangent[i],fwd[i]);
        }
    }
    const auto raw = base;
    for (size_t i = 0; i < n; ++i) {
        Vec v = raw[i > 1 ? i-2 : 0]*0.15 + raw[i ? i-1 : 0]*0.25 + raw[i]*0.20
              + raw[std::min(i+1,n-1)]*0.25 + raw[std::min(i+2,n-1)]*0.15;
        base[i] = ortho(v,tangent[i],raw[i]);
    }
}

struct Tally {
    size_t jumps = 0;
    double scored = 0, unscored = 0;
    Worst worst;
};

void measure(Tally& result, const Index& index, const Points& tangents, size_t k,
             const std::string& id, ConsensusParams cp) {
    const auto start = index.starts[k], n = index.starts[k+1]-start;
    auto arc = std::span(index.arc).subspan(start,n);
    if (n < 3) {
        if (n) result.unscored += arc.back();
        return;
    }
    auto tangent = std::span(tangents).subspan(start,n);
    const double spacing = cp.sheet_spacing;
    const double radius = cp.radius ? cp.radius : 2.5*spacing;
    const double window = cp.window ? cp.window : 3*spacing;
    const double slab = std::max(1.5*cp.step,0.25*spacing);
    const double cross = std::cos(cp.cross_angle*std::numbers::pi/180);
    Points normals(n);
    struct Hit { double score; size_t sample; };
    std::vector<std::map<size_t,Hit>> best(n);
    for (size_t i = 0; i < n; ++i) {
        double tensor[9]{};
        bool has_cross = false;
        Vec p = index.xyz[start+i];
        index.near(p, radius, [&](size_t j, double d2) {
            const size_t owner = index.owner[j];
            if (owner == k) return;
            const auto t = tangents[j];
            if (std::abs(dot(t,tangent[i])) < cross) {
                has_cross = true;
                for (size_t a = 0; a < 3; ++a) for (size_t b = 0; b < 3; ++b)
                    tensor[a*3+b] += t[a]*t[b];
            }
            const double along = dot(index.xyz[j]-p,tangent[i]);
            if (std::abs(along) > slab) return;
            Hit hit{along*along+0.25*d2,j};
            auto [it, added] = best[i].emplace(owner, hit);
            const auto prev = it->second;
            if (!added && (hit.score < prev.score || (hit.score == prev.score && j < prev.sample)))
                it->second = hit;
        });
        if (has_cross) normals[i] = normal(tensor,tangent[i]);
    }
    smooth(normals,tangent,arc);
    if (normals.empty()) { result.unscored += arc.back(); return; }
    std::vector<std::map<size_t,double>> offsets(n);
    for (size_t i = 0; i < n; ++i) for (auto [owner,h] : best[i])
        offsets[i][owner] = dot(index.xyz[h.sample]-index.xyz[start+i],normals[i]);

    Values common;
    auto shift = [&](size_t a, size_t b) -> double {
        if (a == b) return NAN;
        common.clear();
        for (auto [owner,x] : offsets[a]) {
            auto it = offsets[b].find(owner);
            if (it != offsets[b].end()) common.push_back(it->second-x);
        }
        return common.size() < cp.min_common ? NAN : -median(common)/spacing;
    };
    std::vector<bool> ok(n);
    std::vector<size_t> locs;
    for (bool ahead : {false,true}) {
        std::vector<size_t> edge(n);
        Values delta(n);
        for (size_t i = 0; i < n; ++i) {
            if (ahead) {
                edge[i] = std::upper_bound(arc.begin(),arc.end(),arc[i]+window)-arc.begin()-1;
                delta[i] = shift(i,edge[i]);
            } else {
                edge[i] = std::lower_bound(arc.begin(),arc.end(),arc[i]-window)-arc.begin();
                delta[i] = shift(edge[i],i);
            }
            if (std::isfinite(delta[i])) ok[i] = true;
        }
        for (size_t i = 0; i < n;) {
            if (!(std::abs(delta[i]) > 0.5)) { ++i; continue; }
            size_t j = i;
            while (j+1 < n && std::abs(delta[j+1]) > 0.5) ++j;
            if (arc[j]-arc[i] >= spacing) {
                const size_t end = ahead ? j : i;
                size_t where = (edge[end]+end)/2;
                double peak = -1;
                for (size_t m = edge[end]; ; ahead ? --m : ++m) {
                    if (m >= 2 && m+2 < n) {
                        double value = std::abs(shift(m-2,m+2));
                        if (std::isfinite(value) && value > peak) { peak = value; where = m; }
                    }
                    if (m == end) break;
                }
                locs.push_back(where);
            }
            i = j+1;
        }
    }
    for (size_t i = 1; i < n; ++i)
        (ok[i-1] && ok[i] ? result.scored : result.unscored) += arc[i]-arc[i-1];
    std::sort(locs.begin(),locs.end());
    size_t count = 0, last = 0;
    for (size_t i : locs) {
        if (!count || arc[i]-arc[last] > std::max(2*cp.step,spacing)) { ++count; last = i; }
    }
    result.jumps += count;
    if (count) result.worst.emplace_back(count,id);
}
} // namespace

Row consensus_shift(const Curves& curves, ConsensusParams cp, size_t workers) {
    require(cp.sheet_spacing > 0 && cp.window >= 0 && cp.step > 0, "invalid consensus parameters");
    Index index(curves,cp.step,true);
    Points tangents(index.xyz.size());
    std::vector<size_t> nonempty;
    for (size_t k = 0; k < curves.size(); ++k) {
        const auto a = index.starts[k], b = index.starts[k+1];
        if (a < b) nonempty.push_back(k);
        if (b-a < 3) continue;
        for (size_t i = a; i < b; ++i) {
            const auto l = i == a ? i : i-1, r = i+1 == b ? i : i+1;
            const auto v = (index.xyz[r]-index.xyz[l])*(1.0/(r-l));
            tangents[i] = v*(1/std::max(norm(v),1e-12));
        }
    }
    const size_t parts = std::max<size_t>(1,std::min(workers,nonempty.size()));
    auto part = [&](size_t w) {
        Tally t;
        for (size_t i = w; i < nonempty.size(); i += parts) {
            size_t k = nonempty[i];
            measure(t,index,tangents,k,curves[k].id,cp);
        }
        return t;
    };
    std::vector<std::future<Tally>> futures;
    for (size_t w = 1; w < parts; ++w) futures.push_back(std::async(std::launch::async,part,w));
    Tally t = part(0);
    for (auto& f : futures) {
        auto local = f.get();
        t.jumps += local.jumps;
        t.scored += local.scored;
        t.unscored += local.unscored;
        t.worst.insert(t.worst.end(),local.worst.begin(),local.worst.end());
    }
    return {{"consensus_jumps",number(t.jumps)}, {"consensus_scored_length_vox",number(t.scored)},
            {"consensus_unscored_length_vox",number(t.unscored)},
            {"consensus_jumps_per_1000_vox",rate(t.jumps,t.scored)},
            {"curves_with_most_consensus_jumps",worst_ids(std::move(t.worst))}};
}
} // namespace fq
