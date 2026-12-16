// SPDX-License-Identifier: Apache-2.0
// Whole-cube tracing. The host sees only sparse ridge nodes and builds one
// graph per family over the full acquisition, including all tile boundaries.
#include "trace_metrics.hpp"
#include "trace_models.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace f9trace {
namespace {
using namespace wf::flow;
using Clock = std::chrono::steady_clock;
using Dims = std::array<int, 3>;
using Nodes = std::array<std::vector<RidgeNode>, 2>;
using File = std::filesystem::path;
constexpr int side = 128, border = 16, core = side-2*border;
constexpr double pitch = 9., min_um = 150., tolerance = 2.;
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class T>
Json num(T x) { return Json(Json::Number{std::to_string(x)}); }

struct Tile {
    int origin;
    double lo, hi;
    bool owns(double v) const { return v >= lo && v < hi; }
};

// Distribute the overlap uniformly. The same half-open partition owns all
// subvoxel positions, even when the data length is odd or shorter than a core.
std::vector<Tile> partition(int n, std::vector<double>& seams) {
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

std::vector<Curve> trace(const Nodes& nodes, std::size_t& kinks) {
    std::vector<QualCurve> curves;
    for (int f : {0,1}) {
        for (const auto& chain : ridge_chains(nodes[f],profile())) {
            auto& curve = curves.emplace_back(QualCurve{f,{}});
            curve.points.reserve(chain.size());
            for (auto id : chain) {
                const auto& p = nodes[f][id].position;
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

Nodes measure(Predictor& model, const File& path, Dims n, Seams& seams, int& windows) {
    const auto ct = read_ct(path,n);
    const auto tx = partition(n[0],seams[0]), ty = partition(n[1],seams[1]), tz = partition(n[2],seams[2]);
    Nodes output;
    std::vector<std::uint8_t> data(side*side*side);
    for (auto z : tz) for (auto y : ty) for (auto x : tx) {
        std::array<int,side> ix{};
        for (int i=0; i<side; ++i) ix[i] = reflect(x.origin+i,n[0]);
        std::size_t k = 0;
        for (int w=0; w<side; ++w) {
            const auto plane = reflect(z.origin+w,n[2])*n[1];
            for (int v=0; v<side; ++v) {
                const auto base = (plane+reflect(y.origin+v,n[1]))*n[0];
                for (int u : ix) data[k++] = ct[base+u];
            }
        }
        auto nodes = model.predict(data,border);
        for (int f : {0,1}) {
            for (auto node : nodes[f]) {
                auto& p = node.position;
                p[0] += float(x.origin);
                p[1] += float(y.origin);
                p[2] += float(z.origin);
                if (x.owns(p[0]) && y.owns(p[1]) && z.owns(p[2])) output[f].push_back(node);
            }
        }
        ++windows;
        if (windows%25==0) std::cerr << "  " << windows << "/" << tx.size()*ty.size()*tz.size()
                                      << " ventanas" << std::endl;
    }
    return output;
}

Json seconds(Clock::time_point start, Clock::time_point end) {
    return num(std::chrono::duration<double>(end-start).count());
}

Json run(Predictor& model, const Json& job) {
    const File folder = job.at("folder").str();
    const auto& shape = job.at("zyx").array();
    check(shape.size()==3, "expected three dimensions");
    Dims n{};
    for (std::size_t i=0; i<3; ++i) {
        auto size = shape[2-i].size_value();
        check(size>=2 && size<=512, "invalid input dimension");
        n[i] = int(size);
    }
    const auto t0 = Clock::now();
    Seams seams;
    int windows = 0;
    auto nodes = measure(model,folder/"ct.u8",n,seams,windows);
    const auto t1 = Clock::now();
    std::size_t kinks = 0;
    auto paths = trace(nodes,kinks);
    const auto t2 = Clock::now();
    save(folder/"fibres.bin",paths);
    // The first read of any human geometry is after the trace is written.
    auto result = score(truth(folder/"truth.bin",n),paths,tolerance,seams);
    return Json(Json::Object{
        {"id",job.at("id")}, {"backend",Json(model.describe())}, {"windows",num(windows)},
        {"nodes_v",num(nodes[0].size())}, {"nodes_h",num(nodes[1].size())}, {"kinks",num(kinks)},
        {"predict_ridge_s",seconds(t0,t1)}, {"link_s",seconds(t1,t2)},
        {"save_score_s",seconds(t2,Clock::now())}, {"metrics",std::move(result)}
    });
}

void selftest() {
    for (int n : {40,96,97,192,225,450}) {
        std::vector<double> seams;
        auto tiles = partition(n,seams);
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
    Nodes nodes;
    for (int i=1; i<65; ++i)
        nodes[0].push_back({{float(i),5,2},{1,0,0},{0,0,1},1});
    for (int i=1; i<12; ++i)
        nodes[1].push_back({{float(i),15,2},{1,0,0},{0,0,1},1});
    const std::vector<Curve> human{{1,1,{{1,5,2},{64,5,2}}}};
    Seams seams;
    seams[0] = {31.5};
    std::size_t kinks = 0;
    auto prediction = trace(nodes,kinks);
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
        check(argc==8,"usage: trace DEVICE KIND WEIGHTS SHA256 CHECKPOINT_SHA256 JOBS_JSON 128");
        check(std::string(argv[7])=="128", "expected 128 cubed windows");
        const auto jobs = wf::flow::read_json(argv[6]);
        Predictor model(argv[1],argv[2],argv[3],argv[4],argv[5],128);
        for (const auto& job : jobs.array()) {
            std::cerr << "  " << job.at("id").str() << std::endl;
            std::cout << run(model,job).dump() << std::endl;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "trace: " << e.what() << '\n';
        return 1;
    }
}
