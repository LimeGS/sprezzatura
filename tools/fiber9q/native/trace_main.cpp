// SPDX-License-Identifier: Apache-2.0
// Whole-cube tracing. One graph per family spans all tile boundaries.
// Map and temperature passes also retain the dense native probabilities.
#include "trace_metrics.hpp"
#include "trace_ablation.hpp"
#include "ridge_cost.hpp"
#include "trace_models.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string_view>

namespace f9trace {
namespace {
using namespace wf::flow;
using Clock = std::chrono::steady_clock;
using Dims = std::array<int, 3>;
using Nodes = std::array<std::vector<RidgeNode>, 2>;
using File = std::filesystem::path;
constexpr int default_halo = 16;
constexpr double pitch = 9., min_um = 150., tolerance = 2.;
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class T>
Json num(T x) { return Json(Json::Number{std::to_string(x)}); }

int tile_side(std::string_view kind, std::string_view arg) {
    check(kind=="qual" || kind=="fiber9q","expected qual or fiber9q");
    if (arg=="128") return 128;
    if (arg=="192") return 192;
    if (kind=="fiber9q" && arg=="96") return 96;
    if (kind=="fiber9q" && arg=="160") return 160;
    for (int n : {224,256,264,288,320,384})
        if (arg==std::to_string(n) && (kind=="fiber9q" || n==256 || n==320)) return n;
    throw std::invalid_argument("unsupported tile side for network");
}

struct Tile {
    int origin;
    double lo, hi;
    bool owns(double v) const { return v >= lo && v < hi; }
};

// Distribute the overlap uniformly. The same half-open partition owns all
// subvoxel positions, even when the data length is odd or shorter than a core.
std::vector<Tile> partition(int n, int core, std::vector<double>& seams, int border) {
    const int count = (n+core-1)/core;
    auto start = [=](int i) { return count==1 ? (n-core)/2 : i*(n-core)/(count-1); };
    std::vector<Tile> output;
    double lo = -.5;
    for (int i=0; i<count; ++i) {
        const double hi = (i+1==count ? n : (start(i)+core+start(i+1))/2) - .5;
        output.push_back({start(i)-border, lo, hi});
        if (i+1<count) seams.push_back(hi);
        lo = hi;
    }
    return output;
}

int reflect(int v, int n) {
    int period = 2*(n-1);
    v %= period;
    if (v<0) v+=period;
    return v<n ? v : period-v;
}

std::vector<std::uint8_t> read_ct(const File& path, Dims n) {
    const std::size_t size = std::size_t(n[0])*n[1]*n[2];
    check(std::filesystem::file_size(path)==size, "incorrect CT size");
    std::vector<std::uint8_t> ct(size);
    std::ifstream input(path, std::ios::binary);
    input.read(reinterpret_cast<char*>(ct.data()), std::streamsize(size));
    check(bool(input), "truncated CT");
    return ct;
}

template<class T>
T read(std::istream& in) {
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    check(bool(in), "truncated annotation");
    return value;
}

std::vector<Curve> truth(const File& path, Dims n) {
    std::ifstream in(path, std::ios::binary);
    const auto count = read<std::uint32_t>(in);
    check(count>0 && count<=100000, "invalid number of runs");
    std::vector<Curve> runs;
    std::size_t total = 0;
    while (runs.size()<count) {
        const auto family = read<std::uint32_t>(in);
        const auto parent = read<std::int32_t>(in);
        const auto size = read<std::uint32_t>(in);
        total += size;
        check(size>=2 && total<=10000000, "invalid human run");
        Curve run{int(family),parent,{}};
        run.points.reserve(size);
        for (std::uint32_t i=0; i<size; ++i) {
            const Point p{read<float>(in), read<float>(in), read<float>(in)};
            check(p.x>=-.5 && p.x<n[0]-.5 && p.y>=-.5 && p.y<n[1]-.5 &&
                  p.z>=-.5 && p.z<n[2]-.5, "human point outside CT");
            run.points.push_back(p);
        }
        runs.push_back(std::move(run));
    }
    check(in.peek()==std::char_traits<char>::eof(), "trailing human data");
    return runs;
}

template<class T>
void write(std::ostream& out, T x) { out.write(reinterpret_cast<const char*>(&x), sizeof(x)); }

void save(const File& path, const std::vector<Curve>& paths) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write("SPZFIBR1", 8);
    for (const auto& c : paths) {
        write(out, std::uint8_t(c.family-1));
        write(out, std::uint32_t(c.points.size()));
        for (const auto& p : c.points) {
            write(out, float(p.x));
            write(out, float(p.y));
            write(out, float(p.z));
        }
    }
    out.close();
}

// Same link, dedup and bridge profile as workflow/fibre_stream.cpp for
// tracer=ridge. Use straight links and no sheet prior for either model.
RidgeOptions profile() {
    RidgeOptions o;
    o.greedy = true;
    o.reach = 3.5;
    o.lateral = .5;
    o.off_plane = .2;
    o.turn_degrees = 35;
    o.normal_degrees = 30;
    o.thin_lateral = 1.5;
    o.dedup = 1.8;
    o.bridge_reach = 24;
    o.bridge_turn_degrees = 45;
    o.bridge_lateral = .35;
    o.bridge_off_plane = .15;
    o.bridge_slack = 1.2;
    o.bridge_tail = 8;
    o.bridge_normal_degrees = 55;
    o.bridge_kink_degrees = 40;
    return o;
}

std::vector<Curve> trace(const Nodes& nodes, std::size_t& kinks, const Experiment& mode, Evidence& evidence) {
    auto options = profile();
    if (mode.variant=='Q') options.dedup = 2.4;
    if (mode.variant=='T') options.dedup = 0;
    std::vector<QualCurve> curves;
    for (int f : {0,1}) {
        auto cost = [&](std::uint32_t i, std::uint32_t j) {
            return mode.link() ? evidence.penalty(f,i,j) : .75;
        };
        // U uses exactly the neutral affinity cost on every admissible edge.
        const auto chains = (mode.variant=='P' || mode.variant=='U')
            ? ridge_chains_global(nodes[f],options,cost)
            : mode.link() ? ridge_chains_cost(nodes[f],options,cost)
                          : ridge_chains(nodes[f],options);
        for (const auto& chain : chains) {
            auto& curve = curves.emplace_back(QualCurve{f,{}});
            curve.points.reserve(chain.size());
            for (auto id : chain) {
                // M preserves all linking, deduplication and gap decisions.
                // Cut kinks and evaluate the length on the refined geometry.
                const auto* p = mode.variant=='M' ? evidence.post[f].at(id).data()
                                                : nodes[f][id].position;
                curve.points.push_back({p[0],p[1],p[2]});
            }
        }
    }
    kinks = ridge_kink_cut(curves,69.12/pitch,50.);
    std::vector<Curve> paths;
    for (const auto& c : curves) {
        // The kink cutter keeps untouched chains regardless of their length.
        double arc = 0;
        for (std::size_t i=1; i<c.points.size(); ++i) {
            const auto& a = c.points[i-1];
            const auto& b = c.points[i];
            arc += std::hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]);
        }
        if (arc*pitch < min_um) continue;
        auto& path = paths.emplace_back(Curve{c.family+1,0,{}});
        path.points.reserve(c.points.size());
        for (const auto& p : c.points) path.points.push_back({p[0],p[1],p[2]});
    }
    return paths;
}

struct Timing {
    int windows = 0;
    double network_s = 0;
    Clock::duration warmup{};
    Json::List window_ms;
};

template<class Consumer>
void visit_grid(Dims n, Seams& seams, int side, int border, Consumer consume) {
    const int core = side-2*border;
    const auto tx = partition(n[0],core,seams[0],border);
    const auto ty = partition(n[1],core,seams[1],border);
    const auto tz = partition(n[2],core,seams[2],border);

    for (auto z : tz) for (auto y : ty) for (auto x : tx)
        consume(x,y,z,tx.size()*ty.size()*tz.size());
}

template<class Consumer>
void visit_tiles(const File& path, Dims n, Seams& seams, int side, int border, Consumer consume) {
    const auto ct = read_ct(path,n);
    std::vector<std::uint8_t> data(std::size_t(side*side*side));
    std::vector<int> ix(static_cast<std::size_t>(side));
    visit_grid(n,seams,side,border,[&](Tile x, Tile y, Tile z, std::size_t total) {
        for (int i=0; i<side; ++i) ix[std::size_t(i)] = reflect(x.origin+i,n[0]);
        std::size_t k = 0;
        for (int w=0; w<side; ++w) {
            const auto plane = reflect(z.origin+w,n[2])*n[1];
            for (int v=0; v<side; ++v) {
                const auto base = (plane+reflect(y.origin+v,n[1]))*n[0];
                for (int u : ix) data[k++] = ct[base+u];
            }
        }
        consume(data,x,y,z,total);
    });
}

// Half-open subvoxel boundaries are half-integers. At integer centres,
// ownership is a disjoint block, even for an odd extent or overlapping cores.
void stitch(std::vector<float>& out, Dims n, std::span<const float> tile, int side, int halo,
            const Tile& x, const Tile& y, const Tile& z) {
    const std::size_t vol = std::size_t(n[0])*n[1]*n[2], strip = std::size_t(side)*side*side;
    check(out.size()==vol*2 && tile.size()==strip*2,"unexpected presence dimensions");
    for (const Tile* axis : {&x,&y,&z})
        check(int(std::ceil(axis->lo))-axis->origin>=halo &&
              int(std::ceil(axis->hi))-axis->origin<=side-halo,"map halo violation");
    const int left = int(std::ceil(x.lo)), right = int(std::ceil(x.hi));
    for (int f : {0,1}) for (int k=int(std::ceil(z.lo)); k<z.hi; ++k)
        for (int j=int(std::ceil(y.lo)); j<y.hi; ++j) {
            const auto dest = f*vol+(std::size_t(k)*n[1]+j)*n[0]+left;
            const auto src = f*strip+(std::size_t(k-z.origin)*side+(j-y.origin))*side+(left-x.origin);
            std::copy_n(tile.data()+src,right-left,out.data()+dest);
        }
}

// Apply ownership to subvoxel positions in global coordinates, before
// optional auxiliary displacement. Keep the same rule across all passes.
bool owned(RidgeNode& node, Tile x, Tile y, Tile z) {
    auto& p = node.position;
    p[0] += float(x.origin);
    p[1] += float(y.origin);
    p[2] += float(z.origin);
    return x.owns(p[0]) && y.owns(p[1]) && z.owns(p[2]);
}

Nodes measure(Predictor& model, const File& path, Dims n, Seams& seams, int side, int border,
              bool timed, bool warm, Timing& timing, const Experiment& mode, Evidence& evidence) {
    Nodes output;
    const bool tta = mode.variant=='R';
    visit_tiles(path,n,seams,side,border,[&](const auto& data, Tile x, Tile y, Tile z, std::size_t total) {
        AuxRows auxiliary;
        auto* heads = mode.auxiliary() ? &auxiliary : nullptr;
        if (warm && timing.windows==0) {
            // Prime this worker once on real CT with the same synchronization
            // as timed calls. Never add its nodes to the acquisition graph.
            double ignored = 0;
            const auto start = Clock::now();
            model.predict(data,border,&ignored,mode.threshold(),heads,tta);
            auxiliary = {};
            timing.warmup = Clock::now()-start;
        }
        const auto start = timed ? Clock::now() : Clock::time_point{};
        auto nodes = model.predict(data,border,timed ? &timing.network_s : nullptr,mode.threshold(),heads,tta);
        if (timed) {
            const auto elapsed = std::chrono::duration<double,std::milli>(Clock::now()-start);
            timing.window_ms.push_back(num(elapsed.count()));
        }
        for (int f : {0,1}) {
            if (heads) check(auxiliary[f].size()==nodes[f].size(),"missing auxiliary output");
            for (std::size_t i=0; i<nodes[f].size(); ++i) {
                auto node = nodes[f][i];
                if (!owned(node,x,y,z)) continue;
                if (heads) {
                    const auto& raw = nodes[f][i].position;
                    Dims voxel{int(std::round(raw[0]))+x.origin, int(std::round(raw[1]))+y.origin,
                               int(std::round(raw[2]))+z.origin};
                    evidence.apply(node,auxiliary[f][i],mode,f,voxel,n);
                }
                output[f].push_back(node);
            }
        }
        if (++timing.windows%25==0)
            std::cerr << "  " << timing.windows << "/" << total << " ventanas" << std::endl;
    });
    return output;
}

Json seconds(Clock::time_point start, Clock::time_point end) {
    return num(std::chrono::duration<double>(end-start).count());
}

Dims dimensions(const Json& job) {
    const auto& shape = job.at("zyx").array();
    check(shape.size()==3, "expected three dimensions");
    Dims n{};
    for (std::size_t i=0; i<3; ++i) {
        auto size = shape[2-i].size_value();
        check(size>=2 && size<=512, "invalid input dimension");
        n[i] = int(size);
    }
    return n;
}

void save_presence(const File& folder, const std::vector<float>& out) {
    const auto volume = out.size()/2;
    for (std::size_t i=0; i<volume; ++i) {
        const float v = out[i], h = out[i+volume];
        check(v>=0 && h>=0 && v+h<=1.00001f,"invalid or uncovered V/H voxel");
    }
    std::ofstream stream(folder/"presence.f32",std::ios::binary);
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream.write(reinterpret_cast<const char*>(out.data()),std::streamsize(out.size()*sizeof(float)));
    stream.close();
}

// The map-only pass reads no annotations and never constructs ridges.
// Use a separate worker so map downloads cannot affect trace timings.
Json presence(Predictor& model, const Json& job, int side, int halo, bool cache) {
    const File folder = job.at("folder").str();
    const auto n = dimensions(job);
    std::vector<float> out(2ull*n[0]*n[1]*n[2],std::numeric_limits<float>::quiet_NaN());
    std::ofstream stream;
    if (cache) {
        stream.exceptions(std::ios::badbit | std::ios::failbit);
        stream.open(folder/"tiles.f32",std::ios::binary);
    }
    Seams seams;
    int windows = 0;
    double network_s = 0;
    visit_tiles(folder/"ct.u8",n,seams,side,halo,[&](const auto& data, Tile x, Tile y, Tile z, std::size_t) {
        const auto start = Clock::now();
        const auto tile = model.probabilities(data);
        if (cache) {
            network_s += std::chrono::duration<double>(Clock::now()-start).count();
            stream.write(reinterpret_cast<const char*>(tile.data()),std::streamsize(tile.size()*sizeof(float)));
        }
        stitch(out,n,tile,side,halo,x,y,z);
        ++windows;
    });
    if (cache) stream.close();
    save_presence(folder,out);
    Json::Object record{{"id",job.at("id")},{"windows",num(windows)},{"side",num(side)},
                        {"halo",num(halo)},{"values",num(out.size())}};
    if (cache) {
        const auto peak = model.pool_peak_bytes();
        record.emplace("network_s",num(network_s));
        record.emplace("pool_peak_bytes",peak ? num(peak) : Json());
    }
    return Json(std::move(record));
}

// Recompute ridge geometry for each threshold. The original full halo
// participates in measurement before subvoxel ownership is applied.
Json replay(Replay& model, const Json& job, int side, int halo) {
    const File folder = job.at("folder").str();
    const auto& tiles = job.at("tiles").str();
    const File output = job.at("output").str();
    const auto n = dimensions(job);
    const auto milli = job.at("temperature_milli").integer();
    const auto threshold = job.at("threshold_milli").integer();
    check(milli==1000 || milli==1250 || milli==1500 || milli==2000,"unsupported replay temperature");
    check(threshold>=100 && threshold<=400 && threshold%50==0,"unsupported replay threshold");
    check(File(tiles).is_absolute() && output.is_absolute(),"expected absolute replay paths");
    check(!std::filesystem::exists(std::filesystem::symlink_status(output)),"replay output already exists");
    check(std::filesystem::file_size(folder/"ct.u8")==std::size_t(n[0])*n[1]*n[2],"incorrect CT size");
    Nodes nodes;
    Seams seams;
    std::size_t windows = 0;
    double ridge_s = 0;
    visit_grid(n,seams,side,halo,[&](Tile x, Tile y, Tile z, std::size_t total) {
        const auto local = model.predict(tiles,total,windows++,halo,int(milli),float(threshold)/1000.f,ridge_s);
        for (int f : {0,1}) for (auto node : local[f])
            if (owned(node,x,y,z)) nodes[f].push_back(node);
    });
    std::size_t kinks = 0;
    Evidence evidence;
    const auto start = Clock::now();
    const auto paths = trace(nodes,kinks,{},evidence);
    const auto linked = Clock::now();
    save(output,paths);
    auto metrics = score(truth(folder/"truth.bin",n),paths,tolerance,seams);
    const auto scored = Clock::now();
    const auto peak = model.pool_peak_bytes();
    return Json(Json::Object{
        {"id",job.at("id")},{"windows",num(windows)},{"side",num(side)},{"halo",num(halo)},
        {"temperature_milli",num(milli)},{"threshold_milli",num(threshold)},
        {"nodes_v",num(nodes[0].size())},{"nodes_h",num(nodes[1].size())},{"kinks",num(kinks)},
        {"ridge_s",num(ridge_s)},{"link_s",seconds(start,linked)},{"save_score_s",seconds(linked,scored)},
        {"metrics",std::move(metrics)},{"pool_peak_bytes",peak ? num(peak) : Json()}
    });
}

// One softmax per tile, retaining the halo for every ridge extraction.
// A temperature only changes the joint foreground probability. Each set
// of nodes forms an independent whole-cube graph, with fixed settings.
Json sweep(Predictor& model, const Json& job, int side, bool warm, int halo) {
    const File folder = job.at("folder").str();
    const auto n = dimensions(job);
    constexpr auto count = temperatures_milli.size();
    std::array<Nodes,count> nodes;
    std::array<double,count> ridge{};
    std::vector<float> out(2ull*n[0]*n[1]*n[2],std::numeric_limits<float>::quiet_NaN());
    Seams seams;
    Timing timing;
    visit_tiles(folder/"ct.u8",n,seams,side,halo,[&](const auto& data, Tile x, Tile y, Tile z, std::size_t) {
        if (warm && timing.windows==0) {
            const auto start = Clock::now();
            model.sweep(data,halo);
            timing.warmup = Clock::now()-start;
        }
        const auto tile = model.sweep(data,halo);
        ++timing.windows;
        timing.network_s += tile.network_s;
        stitch(out,n,tile.presence,side,halo,x,y,z);
        for (std::size_t k=0; k<count; ++k) {
            ridge[k] += tile.ridge_s[k];
            for (int f : {0,1}) for (auto node : tile.nodes[k][f])
                if (owned(node,x,y,z)) nodes[k][f].push_back(node);
        }
    });
    save_presence(folder,out);
    std::array<std::vector<Curve>,count> predictions;
    std::array<double,count> save_s{}, link_s{};
    std::array<std::size_t,count> kinks{};
    for (std::size_t k=0; k<count; ++k) {
        Evidence evidence;
        const auto start = Clock::now();
        predictions[k] = trace(nodes[k],kinks[k],{},evidence);
        const auto linked = Clock::now();
        save(folder/("fibres-"+std::to_string(temperatures_milli[k])+".bin"),predictions[k]);
        link_s[k] = std::chrono::duration<double>(linked-start).count();
        save_s[k] = std::chrono::duration<double>(Clock::now()-linked).count();
    }
    // No annotation data enters the map, node or curve computations.
    const auto annotations = truth(folder/"truth.bin",n);
    Json::List traces;
    for (std::size_t k=0; k<count; ++k) {
        const auto start = Clock::now();
        auto metrics = score(annotations,predictions[k],tolerance,seams);
        save_s[k] += std::chrono::duration<double>(Clock::now()-start).count();
        traces.emplace_back(Json::Object{
            {"temperature_milli",num(temperatures_milli[k])},
            {"nodes_v",num(nodes[k][0].size())}, {"nodes_h",num(nodes[k][1].size())},
            {"kinks",num(kinks[k])}, {"ridge_s",num(ridge[k])}, {"link_s",num(link_s[k])},
            {"save_score_s",num(save_s[k])}, {"metrics",std::move(metrics)}
        });
    }
    const auto peak = model.pool_peak_bytes();
    return Json(Json::Object{
        {"id",job.at("id")}, {"backend",Json(model.describe())}, {"windows",num(timing.windows)},
        {"side",num(side)}, {"halo",num(halo)}, {"values",num(out.size())},
        {"network_s",num(timing.network_s)}, {"warmup_s",num(std::chrono::duration<double>(timing.warmup).count())},
        {"pool_peak_bytes",peak ? num(peak) : Json()}, {"traces",Json(std::move(traces))}
    });
}

Json run(Predictor& model, const Json& job, int side, bool timed, bool warm, const Experiment& mode, int halo) {
    const File folder = job.at("folder").str();
    const auto n = dimensions(job);
    const auto t0 = Clock::now();
    Seams seams;
    Timing timing;
    Evidence evidence;
    auto nodes = measure(model,folder/"ct.u8",n,seams,side,halo,timed,warm,timing,mode,evidence);
    const auto t1 = Clock::now();
    std::size_t kinks = 0;
    auto paths = trace(nodes,kinks,mode,evidence);
    const auto t2 = Clock::now();
    save(folder/"fibres.bin",paths);
    // The first read of any human geometry is after the trace is written.
    auto result = score(truth(folder/"truth.bin",n),paths,tolerance,seams);
    const auto t3 = Clock::now();
    Json::Object record{
        {"id",job.at("id")}, {"backend",Json(model.describe())}, {"windows",num(timing.windows)},
        {"nodes_v",num(nodes[0].size())}, {"nodes_h",num(nodes[1].size())}, {"kinks",num(kinks)},
        {"predict_ridge_s",seconds(t0,t1-timing.warmup)}, {"link_s",seconds(t1,t2)},
        {"save_score_s",seconds(t2,t3)}, {"metrics",std::move(result)}
    };
    if (mode.variant) {
        record.emplace("halo",num(halo));
        record.emplace("views",num(mode.variant=='R' ? 4 : 1));
        record.emplace("variant",Json(std::string(1,mode.variant)));
        record.emplace("threshold_milli",num(mode.milli));
        record.emplace("shifted",num(evidence.shifted));
        record.emplace("rotated",num(evidence.rotated));
        record.emplace("centre_nodes",num(evidence.centre_nodes));
        record.emplace("affinity_edges",num(evidence.affinity_edges));
    }
    if (timed) {
        const auto peak = model.pool_peak_bytes();
        record.emplace("pool_peak_bytes",peak ? num(peak) : Json());
        record.emplace("side",num(side));
        record.emplace("network_s",num(timing.network_s));
        record.emplace("warmup_s",num(std::chrono::duration<double>(timing.warmup).count()));
        record.emplace("window_ms",Json(std::move(timing.window_ms)));
    }
    return Json(std::move(record));
}

void check_partition(int side, std::size_t small, std::size_t large, int border = default_halo) {
    const int core = side-2*border;
    for (int n : {2,40,core-1,core,core+1,2*core,225,450}) {
        std::vector<double> seams;
        auto tiles = partition(n,core,seams,border);
        check(seams.size()+1==tiles.size(),"invalid seam count");
        if (n==225) check(tiles.size()==small,"incorrect small cube tiling");
        if (n==450) check(tiles.size()==large,"incorrect large cube tiling");
        for (int i=-2; i<4*n-2; ++i) {
            auto x = .25*i;
            int owners = 0;
            for (auto t : tiles) if (t.owns(x)) {
                ++owners;
                check(x>=t.origin+border-.5 && x<t.origin+border+core-.5,"halo error");
            }
            check(owners==1,"invalid tile ownership");
        }
        check(reflect(-1,n)==1 && reflect(n,n)==n-2,"reflection error");
    }
}

void check_maps() {
    constexpr int n = 17, halo = 8, side = 24, core = side-2*halo;
    std::vector<double> seams;
    auto axis = partition(n,core,seams,halo);
    std::vector<float> out(2*n*n*n,-1), tile(2*side*side*side);
    for (auto z : axis) for (auto y : axis) for (auto x : axis) {
        int i = 0;
        for (int f : {0,1}) for (int k=0;k<side;++k) for (int j=0;j<side;++j) for (int u=0;u<side;++u)
            tile[i++] = float(((f*n+k+z.origin)*n+j+y.origin)*n+u+x.origin);
        stitch(out,{n,n,n},tile,side,halo,x,y,z);
    }
    for (std::size_t i=0; i<out.size(); ++i) check(out[i]==float(i),"misaligned map tile");
}

int parse_halo(int side, std::string_view arg) {
    for (int halo : {8,12,16,24,32}) if (arg==std::to_string(halo) && 2*halo<side) return halo;
    throw std::invalid_argument("unsupported halo");
}

void check_temperature() {
    for (int milli : {1000,750,500,350,250,1250,1500,2000}) {
        float last = -1;
        for (int i=0; i<=256; ++i) {
            const float p = i/256.f;
            float v = p*.25f, h = p*.75f;
            temper_presence(v,h,milli);
            const double expected = i==0 || i==256 ? p :
                1./(1+std::exp(-std::log(double(p)/(1-p))*1000./milli));
            check(std::abs((v+h)-expected)<1.e-7 && std::abs(h-v*3)<1.e-7f,
                  "temperature probability or family ratio mismatch");
            check(v+h>=last,"temperature broke monotonicity");
            last = v+h;
            if (milli==1000) check(v==p*.25f && h==p*.75f,"temperature control changed a probability");
        }
    }
}

void selftest() {
    check_temperature();
    check_maps();
    check_partition(256,1,2,12);
    check_partition(264,1,2,8);
    check_partition(264,2,3,24);
    check_partition(264,2,3,32);
    check_partition(96,4,8);
    check_partition(128,3,5);
    check_partition(160,2,4);
    check_partition(192,2,3);
    for (int side : {224,256}) check_partition(side,2,3);
    for (int side : {264,288,320,384}) check_partition(side,1,2);
    Nodes nodes;
    for (int i=1; i<65; ++i)
        nodes[0].push_back({{float(i),5,2},{1,0,0},{0,0,1},1});
    for (int i=1; i<12; ++i)
        nodes[1].push_back({{float(i),15,2},{1,0,0},{0,0,1},1});
    const std::vector<Curve> human{{1,1,{{1,5,2},{64,5,2}}}};
    Seams seams;
    seams[0] = {31.5};
    std::size_t kinks = 0;
    Evidence evidence;
    auto prediction = trace(nodes,kinks,{},evidence);
    auto result = score(human,prediction,tolerance,seams);
    auto& m = result.at("all");
    check(prediction.size()==1 && m.at("longest_fraction").number()>.999 &&
          m.at("seam_survived").integer()==1 && kinks==0,"broken synthetic trace");
    check(score(human,{},tolerance).at("all").at("skeleton_recall").number()==0,"empty trace error");
}
} // namespace
} // namespace f9trace

int main(int argc, char** argv) {
    using namespace f9trace;
    try {
        if (argc==2 && std::string(argv[1])=="selftest") {
            selftest();
            return 0;
        }
        if (argc==6 && std::string_view(argv[2])=="replay") {
            const int side = tile_side("fiber9q",argv[4]);
            const int halo = parse_halo(side,argv[5]);
            const auto jobs = wf::flow::read_json(argv[3]);
            Replay model(argv[1],side);
            std::set<std::string> ids;
            for (const auto& job : jobs.array()) {
                const auto& id = job.at("id").str();
                check(!id.empty() && ids.insert(id).second,"invalid or repeated trial id");
                std::cout << replay(model,job,side,halo).dump() << std::endl;
            }
            return 0;
        }
        const bool cache = argc==10 && std::string_view(argv[8])=="cache";
        const bool refine = argc==11 && std::string_view(argv[8])=="refine";
        const bool maps = cache || (argc==10 && std::string_view(argv[8])=="presence");
        const bool temperatures = argc==10 && std::string_view(argv[8])=="sweep";
        check(refine || maps || temperatures || argc==8 || ((argc==9 || argc==11) && std::string_view(argv[8])=="profile"),
              "usage: trace DEVICE KIND WEIGHTS SHA256 CHECKPOINT_SHA256 JOBS_JSON SIDE "
              "[profile [VARIANT THRESHOLD_MILLI] | refine VARIANT HALO | presence HALO | cache HALO | sweep HALO] "
              "or trace DEVICE replay JOBS_JSON SIDE HALO");
        const int side = tile_side(argv[2],argv[7]);
        const int halo = refine || maps || temperatures ? parse_halo(side,argv[argc-1]) : default_halo;
        const bool timed = argc>=9;
        const Experiment mode = refine ? refine_experiment(argv[2],argv[9]) :
                                argc==11 ? experiment(argv[2],argv[9],argv[10]) : Experiment{};
        check(side<=192 || mode.variant || maps || temperatures,"wide contexts require explicit ablation mode");
        const auto jobs = wf::flow::read_json(argv[6]);
        Predictor model(argv[1],argv[2],argv[3],argv[4],argv[5],side);
        bool warm = timed;
        for (const auto& job : jobs.array()) {
            std::cerr << "  " << job.at("id").str() << std::endl;
            const auto record = temperatures ? sweep(model,job,side,warm,halo) :
                                maps ? presence(model,job,side,halo,cache) : run(model,job,side,timed,warm,mode,halo);
            std::cout << record.dump() << std::endl;
            warm = false;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "trace: " << e.what() << '\n';
        return 1;
    }
}
