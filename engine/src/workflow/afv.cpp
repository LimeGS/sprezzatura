#include "host_budget.hpp"
#include "afv_detail.hpp"
#include "edge_samples.hpp"
#include "stencil_fold.hpp"
#include "../solvers/gauge.hpp"
#include "wf/sampling.hpp"
#include <sys/resource.h>
#include <atomic>
#include <exception>
#include <thread>
#include <utility>

namespace wf::flow {
namespace {
using namespace afv_detail;

bool clip(Vec& a, Vec& b, Vec upper) {
    double enter = 0, leave = 1;
    Vec delta;
    for (Index k = 0; k < 3; ++k) {
        delta[k] = checked(b[k] - a[k]);
        if (!delta[k]) {
            if (a[k] < 0 || a[k] > upper[k]) return false;
        } else {
            auto near = -a[k] / delta[k], far = (upper[k] - a[k]) / delta[k];
            enter = std::max(enter, std::min(near, far));
            leave = std::min(leave, std::max(near, far));
        }
    }
    if (leave <= enter) return false;
    for (Index k = 0; k < 3; ++k) {
        b[k] = std::clamp(leave==1 ? b[k] : checked(a[k] + leave * delta[k]), 0.0, upper[k]);
        a[k] = std::clamp(checked(a[k] + enter * delta[k]), 0.0, upper[k]);
    }
    return a != b;
}

using Support = std::function<bool(Shape)>;

bool supported(const Support& mask, Vec left, Vec right) {
    Shape lo, hi;
    for (Index k = 0; k < 3; ++k) {
        double mid = 0.5 * (left[k] + right[k]);
        lo[k] = Index(std::floor(mid));
        hi[k] = Index(std::ceil(mid));
    }
    for (Index z = lo[2]; z <= hi[2]; ++z)
        for (Index y = lo[1]; y <= hi[1]; ++y)
            for (Index x = lo[0]; x <= hi[0]; ++x)
                if (!mask({z,y,x})) return false;
    return true;
}

// A sparse segment can cross a hole even if both endpoints have support.
// Walk exact cell crossings in order, coalescing adjacent supported intervals
// of this edge before computing the physical sampling density.
template<class Fragment>
void fragments(Vec a, Vec b, Vec upper, const Support& mask, Fragment&& emit) {
    if (!clip(a, b, upper)) return;
    if (!mask) { emit(a, b); return; }
    Vec delta, boundary, next;
    for (Index i = 0; i < 3; ++i) {
        delta[i] = b[i] - a[i];
        boundary[i] = delta[i] > 0 ? std::floor(a[i]) + 1 : std::ceil(a[i]) - 1;
        next[i] = delta[i] ? (boundary[i] - a[i]) / delta[i] : 1;
    }
    std::optional<Vec> start;
    Vec left = a;
    double previous = 0;
    for (;;) {
        auto t = std::min(1.0, *std::min_element(next.begin(), next.end()));
        if (t > previous) {
            Vec right;
            for (Index i = 0; i < 3; ++i)
                right[i] = t == 1 ? b[i] : std::clamp(a[i] + t * delta[i], 0.0, upper[i]);
            if (supported(mask, left, right)) {
                if (!start) start = left;
            } else if (start) {
                emit(*start, left);
                start.reset();
            }
            previous = t;
            left = right;
        }
        if (t == 1) break;
        for (Index i = 0; i < 3; ++i) if (next[i] == t) {
            boundary[i] += delta[i] > 0 ? 1 : -1;
            next[i] = (boundary[i] - a[i]) / delta[i];
        }
    }
    if (start) emit(*start, b);
}

struct TileView {
    const AfvTile& tile;
    PhysicalGrid grid{};

    TileView(const AfvTile& input, Shape shape) : tile(input) {
        const auto& dims = tile.probability.shape;
        require(dims.size() == 3 && dims == tile.phase.shape, "invalid AFV winding tile shape");
        Index n = 1;
        for (Index k = 0; k < 3; ++k) {
            require(dims[k] >= 2 && dims[k] <= shape[k] &&
                    tile.offset_zyx[k] <= shape[k] - dims[k], "AFV winding tile outside grid");
            n *= dims[k];
            grid.shape[k] = dims[k];
            grid.origin[2-k] = double(tile.offset_zyx[k]);
            grid.spacing[2-k] = 1;
        }
        require(tile.probability.data.size() == n && tile.phase.data.size() == n,
                "invalid AFV winding tile data");
        for (auto p : tile.probability.data) require(p >= 0 && p <= 1, "invalid AFV surface probability");
        for (auto p : tile.phase.data) checked(p);
        if (auto f = tile.feather) {
            require(f->shape == dims && f->data.size() == n, "invalid AFV feather shape");
            for (auto v : f->data) require(checked(v) >= 0, "negative AFV feather");
        }
        if (auto e = tile.embedding) {
            require(!tile.embedding_at, "duplicate AFV embedding sources");
            require(e->shape.size() == 4 && std::equal(dims.begin(), dims.end(), e->shape.begin())
                    && e->shape[3] && e->data.size() / n == e->shape[3] && e->data.size() % n == 0,
                    "invalid AFV embedding shape");
            for (double v : e->data) checked(v);
        }
    }
};

double sample(const Array& array, const Stencil& stencil, Index channel = 0, Index width = 1) {
    double result = 0;
    for (auto [id,w] : stencil) result += w * array.data[id*width + channel];
    return checked(result);
}

std::vector<double> sample_embedding(const AfvTile& tile, const Stencil& stencil) {
    std::vector<double> values;
    if (auto e = tile.embedding) {
        values.resize(e->shape.back());
        for (Index k=0; k<values.size(); ++k)
            values[k]=sample(*e,stencil,k,values.size());
    } else {
        for (auto [id,w] : stencil) {
            if (!w) continue;
            const auto vector=tile.embedding_at(id);
            if (values.empty()) values.resize(vector.size());
            require(!values.empty() && vector.size()==values.size(),"invalid sampled embedding");
            for (Index k=0; k<values.size(); ++k) values[k]+=w*checked(vector[k]);
        }
    }
    return values;
}

// Choose a single prediction tile for both endpoints. Differences within a
// tile are insensitive to the component's global sign and level.
bool jump(Vec a, Vec b, const std::vector<TileView>& tiles, const AfvOptions& options) {
    const AfvTile* best = nullptr;
    double score = -1;
    Stencil left{}, right{};
    for (const auto& view : tiles) {
        auto x = view.grid.point_stencil(a), y = view.grid.point_stencil(b);
        if (!x || !y) continue;
        auto f = view.tile.feather;
        double strength = f ? std::min(sample(*f, *x), sample(*f, *y)) : 1;
        if (strength <= score) continue;
        best = &view.tile;
        score = strength;
        left = *x;
        right = *y;
    }
    if (!best || sample(best->probability,left) < 0.3 || sample(best->probability,right) < 0.3)
        return false;
    auto delta = std::abs(checked(sample(best->phase,left) - sample(best->phase,right)));
    if (delta >= options.cut_phase_turns) return true;
    if ((!best->embedding && !best->embedding_at) || delta < 0.25) return false;
    const auto l = sample_embedding(*best,left), r = sample_embedding(*best,right);
    require(l.size()==r.size(),"inconsistent sampled embeddings");
    double aa = 0, bb = 0, ab = 0;
    for (Index k = 0; k < l.size(); ++k) {
        double x = l[k], y = r[k];
        aa += x*x;
        bb += y*y;
        ab += x*y;
    }
    double x = std::sqrt(checked(aa)), y = std::sqrt(checked(bb));
    return x > 1e-6 && y > 1e-6 && checked(ab) / x / y < options.cut_min_cosine;
}

class Sampler {
    const PhysicalGrid& grid;
    Index available;
    Constraints result;
    const std::function<void(Constraints&&)>& sink;
    double weight;
    struct Job { Vec a, b; Index count; };
    struct Term { double node, coefficient; };
    static constexpr Index batch_rows = 65536;
    const bool direct;
    std::vector<Job> queue;
    Index queued = 0;

    static bool constrained(bool paged) {
        struct rlimit limit{};
        if (getrlimit(RLIMIT_AS,&limit)!=0) return true;
        // A page sink can already hold a solver and mapped files. Under
        // a fixed address budget, never assume room for a second batch
        // or worker stacks. Small resident runs share the hash pool limit.
        return (paged && limit.rlim_cur!=RLIM_INFINITY) || limit.rlim_cur<=(128U<<20);
    }

    void add(const Stencil& a, const Stencil& b, double strength) {
        append(a,1);
        append(b,-1);
        result.weights.data.push_back(strength);
        if (sink && result.weights.data.size()==4096) sink(take());
    }

    // Both paths sample the original edge, even across page boundaries.
    template<class Emit>
    void sample(const Job& job, Emit emit) const {
        const spline_detail::EdgeSamples samples(job.a, job.b, job.count);
        auto previous = job.a;
        auto stencil = grid.constraint_stencil(job.a);
        require(bool(stencil), "AFV point outside grid");
        for (Index i = 1; i <= job.count; ++i) {
            const Vec next = samples(i);
            auto current = grid.constraint_stencil(next);
            require(bool(current), "AFV sample outside grid");
            require(previous == next || !stencil_detail::same_weights(*stencil, *current),
                    "indistinguishable AFV interpolation weights");
            emit(*stencil,*current);
            previous = next;
            stencil = current;
        }
    }

    std::vector<Term> rows(const Job& job) const {
        std::vector<Term> out;
        out.reserve(job.count*16);
        auto put=[&](const Stencil& s, double sign) {
            for (const auto& term : s) out.push_back({double(term.index),sign*term.coefficient});
        };
        sample(job,[&](const Stencil& a,const Stencil& b) {
            put(a,1);
            put(b,-1);
        });
        require(out.size()==job.count*16,"invalid AFV stencil width");
        return out;
    }

    void drain() {
        if (queue.empty()) return;
        std::vector<std::vector<Term>> done(queue.size());
        std::vector<std::exception_ptr> failed(queue.size());
        const auto workers=std::min<std::size_t>({8,host::inspect().threads,
                                                  queue.size()/64+1});
        std::atomic<std::size_t> cursor{0};
        auto work=[&] {
            for (;;) {
                const auto begin=cursor.fetch_add(64);
                if (begin>=queue.size()) return;
                for (auto i=begin;i<std::min(queue.size(),begin+64);++i) {
                    try { done[i]=rows(queue[i]); }
                    catch (...) { failed[i]=std::current_exception(); }
                }
            }
        };
        {
            std::vector<std::jthread> pool;
            for (std::size_t i=1;i<workers;++i) pool.emplace_back(work);
            work();
        }
        queue.clear();
        queued=0;
        for (std::size_t i=0;i<done.size();++i) {
            if (failed[i]) std::rethrow_exception(failed[i]);
            for (std::size_t row=0;row<done[i].size();row+=16) {
                for (std::size_t k=row;k<row+16;++k) {
                    result.nodes.data.push_back(done[i][k].node);
                    result.coefficients.data.push_back(done[i][k].coefficient);
                }
                result.weights.data.push_back(weight);
                if (sink && result.weights.data.size()==4096) sink(take());
            }
        }
    }

    void append(const Stencil& s, double sign) {
        for (const auto& term : s) {
            result.nodes.data.push_back(double(term.index));
            result.coefficients.data.push_back(sign * term.coefficient);
        }
    }
public:
    Sampler(const PhysicalGrid& g, Index limit, const std::function<void(Constraints&&)>& emit,
            double strength) : grid(g), available(limit), sink(emit), weight(strength),
                               direct(constrained(bool(emit))) {}

    // Each supported run has its own arclength origin. A lag never bridges
    // a winding cut, a mask gap or the boundary between two fibres.
    void long_pairs(const std::vector<Vec>& points, const AfvOptions& options) {
        if (points.size()<2) return;
        drain();
        auto length=[](Vec a, Vec b) {
            double sum=0;
            for (Index k=0;k<3;++k) sum+=(a[k]-b[k])*(a[k]-b[k]);
            return std::sqrt(checked(sum));
        };
        std::vector<double> arc(points.size());
        for (Index i=1;i<arc.size();++i) {
            arc[i]=checked(arc[i-1]+length(points[i],points[i-1]));
            require(arc[i]>arc[i-1],"indistinct AFV arclength samples");
        }
        auto at=[&](double t) {
            auto i=Index(std::lower_bound(arc.begin(),arc.end(),t)-arc.begin());
            if (i==arc.size()) return points.back();
            if (arc[i]==t) return points[i];
            Vec p=points[i-1];
            // The historical chain sampler computes the slope first.
            // Reversing these operations changes quantized stencil weights.
            for (Index k=0;k<3;++k) {
                const double slope=(points[i][k]-p[k])/(arc[i]-arc[i-1]);
                p[k]+=slope*(t-arc[i-1]);
            }
            return p;
        };
        const double floor=*std::min_element(grid.spacing.begin(),grid.spacing.end());
        for (double lag:options.lags_um) {
            if (arc.back()<lag || lag<floor) continue;
            const double stride=lag/2;
            const auto last=std::floor((arc.back()-lag)/stride);
            require(last<0x1p53,"AFV lag sample count overflow");
            for (Index k=0;k<=Index(last);++k) {
                auto a=at(k*stride), b=at(k*stride+lag);
                if (length(a,b)<floor) continue;
                require(available,"AFV pair limit exceeded");
                --available;
                auto x=grid.constraint_stencil(a), y=grid.constraint_stencil(b);
                require(x && y && !stencil_detail::same_weights(*x,*y),"invalid AFV long pair");
                add(*x,*y,options.long_weight);
            }
        }
    }

    void segment(Vec a, Vec b) {
        for (Index k = 0; k < 3; ++k) {
            a[k] = checked(grid.origin[k] + grid.spacing[k] * a[k]);
            b[k] = checked(grid.origin[k] + grid.spacing[k] * b[k]);
        }
        const auto square = spline_detail::squared_norm(a, b);
        if (!square) return;
        auto length = std::sqrt(checked(square));
        auto spacing = *std::min_element(grid.spacing.begin(), grid.spacing.end());
        auto count = std::max(1.0, std::ceil(length / spacing));
        require(count <= double(available), "AFV pair limit exceeded");
        auto n = Index(count);
        available -= n;
        if (direct || n>=batch_rows) {
            drain();
            sample({a,b,n},[&](const Stencil& x,const Stencil& y) { add(x,y,weight); });
            return;
        }
        if (n>batch_rows-queued) drain();
        queue.push_back({a,b,n});
        queued += n;
        if (queued==batch_rows) drain();
    }

    Constraints finish() {
        drain();
        return take();
    }

private:
    Constraints take() {
        auto rows = result.nodes.data.size() / 16;
        if (rows) {
            result.nodes.shape = result.coefficients.shape = {rows, 16};
            result.nodes.dtype = "<i8";
            result.weights.shape = {rows};
            result.targets = {{rows}, std::vector<double>(rows, 0)};
            result.groups = {{rows}, std::vector<double>(rows, -1), "<i8"};
        }
        Constraints page;
        std::swap(page,result);
        return page;
    }
};


std::optional<std::string> fibre_family(const Query& q) {
    if (!q.null(1)) return q.text(1);
    if (q.null(2)) return {};
    auto note = parse_json(q.text(2));
    if (note.is_object() && note.has("hv_classification")) {
        const auto& hv = note.at("hv_classification");
        if (hv.is_object() && hv.has("manual_tag") && !hv.at("manual_tag").is_null())
            return hv.at("manual_tag").str();
    }
    return {};
}

} // namespace

std::vector<FibreChain> read_fibre_chains(const Path& file, const Path& geometry,
        const std::string& family, Index max_fibres, std::uint64_t seed) {
    require(family=="all" || family=="HV" || family=="H" || family=="V","unknown AFV family");
    require(max_fibres>0,"expected a positive fibre budget");
    require(file.native().find(char(0))==std::string::npos &&
            geometry.native().find(char(0))==std::string::npos,"invalid AFV path");
    auto path=std::filesystem::canonical(file);
    checkpointed(path);
    auto hash=digest(path);
    std::optional<Digest> descriptor;
    if (!geometry.empty()) {
        require(std::filesystem::file_size(geometry)<=65536,"oversized AFV geometry");
        descriptor=digest(geometry);
    }
    auto db=open_database(path);
    auto h=header(db.get());
    AfvOptions options;
    options.geometry_path=geometry;
    const auto source=calibration(h,options);
    bool tagged=Query(db.get(),"SELECT 1 FROM pragma_table_info('fibers') WHERE name='family'").next();
    auto scan=[&](auto visit) {
        Query q(db.get(),tagged?"SELECT id,family,annotation FROM fibers ORDER BY id":
                                "SELECT id,NULL,annotation FROM fibers ORDER BY id");
        Index n=0;
        while (q.next()) {
            auto tag=fibre_family(q);
            if (family=="all" || (family=="HV" ? tag=="H" || tag=="V" : !tag || tag==family))
                visit(n++,q.integer(0),tag.value_or(""));
        }
        return n;
    };
    Index n=scan([](auto,auto,const auto&){});
    require(n<=h.at("fiber_count").size_value(),"invalid AFV fibre count");
    auto picked=sample_ranks(n,max_fibres,seed);
    std::vector<FibreChain> chains;
    scan([&](Index rank, std::int64_t id, const std::string& tag) {
        if (n<=max_fibres || (chains.size()<picked.size() && picked[chains.size()]==rank))
            chains.push_back({id,tag,{}});
    });
    require(chains.size()==std::min(n,max_fibres),"AFV selection changed");
    Index cursor=0;
    FibreChain* active=nullptr;
    const PhysicalGrid world{{1,1,1},{0,0,0},{1,1,1}};
    read_blocks(db.get(),h,source,world,[&](Vec a, Vec b) {
        if (!active) return;
        if (active->points.empty()) active->points.push_back(a);
        active->points.push_back(b);
    },[&](std::int64_t id) {
        active=cursor<chains.size() && chains[cursor].id==id ? &chains[cursor++] : nullptr;
    });
    db.reset();
    require(cursor==chains.size() && hash==digest(path) && (!descriptor || *descriptor==digest(geometry)),
            "AFV input changed during selection");
    checkpointed(path);
    return chains;
}

static Constraints collect(const Path& file, Shape shape, const Geometry& geometry,
                           double weight, const AfvOptions& options,
                           const std::function<void(Constraints&&)>& sink) {
    require_constraint_arithmetic();
    require(options.lags_um.size()<=64 && options.long_weight>0 &&
            std::isfinite(options.long_weight),"invalid AFV lag options");
    for (double lag:options.lags_um)
        require(lag/2>0 && std::isfinite(lag),"invalid AFV lag");
    Support support=options.support_at;
    require(!options.support || !support,"conflicting AFV supports");
    require(std::isfinite(weight) && weight >= 0, "invalid AFV weight");
    require(options.max_pairs && options.max_pairs <= std::vector<double>().max_size() / 16 &&
            options.max_pairs <= 0x1p53, "invalid AFV pair limit");
    Vec upper;
    Index nodes = 1;
    for (Index i = 0; i < 3; ++i) {
        auto d = shape[2-i];
        require(d >= 2 && nodes <= (std::uint64_t(1) << 53) / d, "invalid AFV grid shape");
        upper[i] = double(d-1);
        nodes *= d;
        require(geometry.spacing[i] > 0 &&
                checked(geometry.origin[i] + upper[i] * geometry.spacing[i]) > geometry.origin[i],
                "invalid AFV grid geometry");
    }
    auto mask = options.support;
    if (mask) {
        require(mask->shape == std::vector<Index>(shape.begin(), shape.end()) &&
                mask->data.size() == nodes, "AFV support shape mismatch");
        bool full = true;
        for (double x : mask->data) {
            require(x == 0 || x == 1, "AFV support must be binary");
            full &= x == 1;
        }
        if (!full) support=[&](Shape p) {
            return mask->data[(p[0]*shape[1]+p[1])*shape[2]+p[2]]!=0;
        };
    }
    require(std::isfinite(options.cut_phase_turns) && options.cut_phase_turns > 0 &&
            options.cut_min_cosine >= -1 && options.cut_min_cosine <= 1, "invalid AFV cut threshold");
    std::vector<TileView> tiles;
    const auto& map_shape=options.winding_grid ? options.winding_shape : shape;
    for (const auto& tile : options.winding) tiles.emplace_back(tile, map_shape);
    auto map_point=[&](Vec point) {
        if (const auto* g=options.winding_grid) {
            for (Index a=0;a<3;++a) {
                require(g->spacing[a]>0 && std::isfinite(g->spacing[a]),"invalid winding map spacing");
                point[a]=checked(((geometry.origin[a]-g->origin[a])+geometry.spacing[a]*point[a])/g->spacing[a]);
            }
        }
        return point;
    };
    Index cuts = 0;
    PhysicalGrid grid{shape, geometry.origin, geometry.spacing};
    require(file.native().find(char(0)) == std::string::npos &&
            options.geometry_path.native().find(char(0)) == std::string::npos, "invalid AFV path");
    auto path = std::filesystem::canonical(file);
    checkpointed(path);
    std::optional<Digest> hash;
    if (!options.caller_confirms) hash = digest(path);
    std::optional<Digest> descriptor;
    if (!options.geometry_path.empty()) {
        require(std::filesystem::file_size(options.geometry_path) <= 65536, "oversized AFV geometry");
        descriptor = digest(options.geometry_path);
    }
    auto db = open_database(path);
    auto h = header(db.get());
    auto source = calibration(h, options);
    Sampler sampler(grid, options.max_pairs,sink,weight);
    // Re-read the same validated snapshot for long pairs. This preserves
    // short-first row order without keeping a catalogue of prior fibres.
    for (int pass=0;pass<(options.lags_um.empty()?1:2);++pass) {
        std::vector<Vec> run;
        auto flush=[&] {
            sampler.long_pairs(run,options);
            run.clear();
        };
        read_blocks(db.get(), h, source, grid, [&](Vec a, Vec b) {
            if (a==b) return;
            bool reaches_end=false;
            fragments(a, b, upper, support, [&](Vec left, Vec right) {
                if (!tiles.empty() && jump(map_point(left), map_point(right), tiles, options)) {
                    if (!pass) ++cuts;
                    flush();
                } else if (!pass) {
                    sampler.segment(left,right);
                } else {
                    reaches_end=right==b;
                    for (Index k=0;k<3;++k) {
                        left[k]=checked(grid.origin[k]+grid.spacing[k]*left[k]);
                        right[k]=checked(grid.origin[k]+grid.spacing[k]*right[k]);
                    }
                    if (!run.empty() && run.back()!=left) flush();
                    if (run.empty()) run.push_back(left);
                    require(run.size()<(1U<<20),"AFV long chain exceeds vertex budget");
                    run.push_back(right);
                }
            });
            if (pass && !reaches_end) flush();
        }, [&](auto) { flush(); });
        flush();
    }
    db.reset();
    require((!hash || *hash == digest(path)) && (!descriptor || *descriptor == digest(options.geometry_path)),
            "AFV input changed during import");
    checkpointed(path);
    auto result = sampler.finish();
    if (sink && !result.weights.data.empty()) sink(std::move(result));
    if (options.cuts) *options.cuts = cuts;
    return result;
}

Constraints afv_constraints(const Path& file, Shape shape, const Geometry& geometry,
                            double weight, const AfvOptions& options) {
    return collect(file,shape,geometry,weight,options,{});
}

void afv_pages(const Path& file, Shape shape, const Geometry& geometry, double weight,
               const AfvOptions& options, const std::function<void(Constraints&&)>& emit) {
    require(bool(emit),"missing AFV page sink");
    collect(file,shape,geometry,weight,options,emit);
}
} // namespace wf::flow
