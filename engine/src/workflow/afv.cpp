#include "host_budget.hpp"
#include "afv_detail.hpp"
#include "afv_recipe.hpp"
#include "wf/winding_import.hpp"
#include "edge_samples.hpp"
#include "../solvers/stencil_fold.hpp"
#include "winding_cut.hpp"
#include "../solvers/gauge.hpp"
#include "wf/sampling.hpp"
#include <sys/resource.h>
#include <atomic>
#include <exception>
#include <thread>
#include <utility>

namespace wf::flow {
double afv_weight(const std::string& profile) {
    if (profile=="afv-v1") return 1;
    if (profile=="recipe-v1") return 3;
    throw std::invalid_argument("unknown AFV weight profile");
}

namespace {
using namespace afv_detail;
using winding_cut_detail::TileView;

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

bool supported(const Support& mask, Shape lo, Shape hi) {
    for (Index z = lo[2]; z <= hi[2]; ++z)
        for (Index y = lo[1]; y <= hi[1]; ++y)
            for (Index x = lo[0]; x <= hi[0]; ++x)
                if (!mask({z,y,x})) return false;
    return true;
}

// Compare (boundary-a)/(b-a) before rounding either difference. Interior
// crossings are normal and positive: boundaries are integers in [1,2^51].
int crossing_order(const Vec& a,const Vec& b,const Vec& boundary,const Vec& next,Index i,Index j) {
    // Two subtractions and a division incur <4 unit roundoffs per ratio.
    // Beyond eight representable steps their order is certain.
    const auto x=std::bit_cast<std::uint64_t>(next[i]), y=std::bit_cast<std::uint64_t>(next[j]);
    if (x+8<y) return -1;
    if (y+8<x) return 1;
    if (a[i]==a[j] && b[i]==b[j] && boundary[i]==boundary[j]) return 0;
    const int sign=product_sum_sign({{boundary[i],b[j]},{-boundary[i],a[j]},{-a[i],b[j]},
                                     {-boundary[j],b[i]},{boundary[j],a[i]},{a[j],b[i]}});
    return (b[i]>a[i])==(b[j]>a[j]) ? sign : -sign;
}

// A sparse segment can cross a hole even if both endpoints have support.
// Walk exact cell crossings in order, coalescing adjacent supported intervals
// of this edge before computing the physical sampling density.
template<class Fragment>
void fragments(Vec a, Vec b, Vec upper, const Support& mask, Fragment&& emit) {
    if (!clip(a, b, upper)) return;
    if (!mask) { emit(a, b); return; }
    Vec delta, boundary, next;
    Shape lo,hi;
    auto crossing = [&](Index i) {
        // An interior crossing can round to t=1. Keep the endpoint as a separate event.
        if ((delta[i] > 0 && boundary[i] < b[i]) || (delta[i] < 0 && boundary[i] > b[i]))
            return (boundary[i] - a[i]) / delta[i];
        return std::numeric_limits<double>::infinity();
    };
    for (Index i = 0; i < 3; ++i) {
        delta[i] = b[i] - a[i];
        boundary[i] = delta[i] > 0 ? std::floor(a[i]) + 1 : std::ceil(a[i]) - 1;
        next[i] = crossing(i);
        lo[i]=Index(delta[i]<0 ? boundary[i] : std::floor(a[i]));
        hi[i]=delta[i] ? lo[i]+1 : Index(std::ceil(a[i]));
    }
    std::optional<Vec> start;
    Vec left = a;
    for (;;) {
        // Even an interval with identical rounded endpoints occupies a cell.
        if (supported(mask,lo,hi)) {
            if (!start) start=left;
        } else if (start) {
            if (*start!=left) emit(*start,left);
            start.reset();
        }
        Index first=3;
        unsigned axes=0;
        for (Index i=0;i<3;++i) if (std::isfinite(next[i])) {
            const int order=first==3 ? -1 : crossing_order(a,b,boundary,next,i,first);
            if (order<0) {
                first=i;
                axes=1u<<i;
            } else if (!order) axes|=1u<<i;
        }
        if (!axes) break;
        const double t=next[first];
        for (Index i=0;i<3;++i) {
            if (!(axes & (1u<<i))) {
                // A moving, non-crossing coordinate is strictly inside this cell.
                if (delta[i]) {
                    const double value=a[i]+t*delta[i];
                    if (value<=double(lo[i])) left[i]=std::nextafter(double(lo[i]),double(hi[i]));
                    else if (value>=double(hi[i])) left[i]=std::nextafter(double(hi[i]),double(lo[i]));
                    else left[i]=value;
                }
                continue;
            }
            left[i]=boundary[i];
            boundary[i] += delta[i] > 0 ? 1 : -1;
            next[i] = crossing(i);
            lo[i]=Index(delta[i]>0 ? left[i] : boundary[i]);
            hi[i]=lo[i]+1;
        }
    }
    if (start && *start!=b) emit(*start, b);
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
                           const std::function<void(Constraints&&)>& sink,
                           std::span<const Predictions> predictions={}) {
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
    // Keep only one decoded tile while traversing the AFV in source order.
    struct CachedTile {
        const Predictions& source;
        Array probability,phase,embedding,feather;
        AfvTile tile;
        TileView view;
        CachedTile(const Predictions& p,Shape grid)
            : source(p),probability(p.probability.read()),phase(p.phase.read()),
              embedding(p.embedding.winding_shape[0] ? Array{} : p.embedding.read()),feather(p.feather.read()),
              tile{probability,phase,p.offset,p.embedding && !p.embedding.winding_shape[0] ? &embedding : nullptr,
                   p.feather ? &feather : nullptr,p.embedding.winding_shape[0] ? winding_embedding(p.embedding) : nullptr},
              view(tile,grid) {}
    };
    std::optional<CachedTile> cached;
    for (const auto& p:predictions) {
        cached.emplace(p,map_shape);
        require(p.probability.winding_shape[0] || cached->view.grid.shape==map_shape,
                "unaligned AFV prediction");
    }
    auto jump=[&](Vec a,Vec b) {
        if (predictions.empty())
            return winding_cut_detail::jump(a,b,tiles,options.cut_phase_turns,options.cut_min_cosine);
        winding_cut_detail::TileHit best;
        for (const auto& p:predictions) {
            auto covers=[&](Vec x) {
                const auto& dims=p.probability.winding_shape;
                for (Index d=0;d<3;++d)
                    if (dims[d] && (x[2-d]<p.offset[d] || x[2-d]>p.offset[d]+dims[d]-1)) return false;
                return true;
            };
            if (!covers(a) || !covers(b)) continue;
            if (&cached->source!=&p) cached.emplace(p,map_shape);
            const auto hit=winding_cut_detail::evaluate_tile(cached->view,a,b,best.strength,
                                                            options.cut_phase_turns,options.cut_min_cosine);
            if (hit.covered) best=hit;
        }
        return best.factor==0;
    };
    const auto* map=options.winding_grid;
    if (map) for (double spacing:map->spacing)
        require(spacing>0 && std::isfinite(spacing),"invalid winding map spacing");
    auto map_point=[&](Vec point) {
        return map ? to_local(point,geometry,{map_shape,map->origin,map->spacing}) : point;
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
                if ((!tiles.empty() || !predictions.empty()) && jump(map_point(left),map_point(right))) {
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

void afv_recipe_pages(const Recipe& r, AfvOptions options, const std::function<void(Constraints&&)>& emit) {
    options.geometry_path=r.afv_geometry.path;
    options.source=r.afv_source;
    options.max_pairs=r.max_pairs;
    options.lags_um=r.lags_um;
    options.long_weight=r.long_weight;
    options.cut_phase_turns=r.cut_phase_turns;
    options.cut_min_cosine=r.cut_min_cosine;
    require(!r.winding_cuts || !r.predictions.empty(),"missing AFV predictions");
    collect(r.afv.path,r.shape,r.geometry,r.fibre_weight,options,emit,
            r.winding_cuts ? std::span<const Predictions>(r.predictions) : std::span<const Predictions>{});
}
} // namespace wf::flow
