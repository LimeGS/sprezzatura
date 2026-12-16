#include "wf/fibre_stream.hpp"
#include "wf/arrays.hpp"
#include "wf/json.hpp"
#include "wf/qual.hpp"
#include "wf/ridge.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <tuple>
#include <unistd.h>

namespace {
namespace fs = std::filesystem;
using namespace wf::flow;
using U8 = unsigned char;

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
template<typename F> void reject(F f) {
    try { f(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("expected fibre stream refusal");
}
struct Scratch {
    Path dir;
    Scratch() {
        auto name = (fs::temp_directory_path()/"wf-fibres-XXXXXX").string();
        check(mkdtemp(name.data()), "scratch");
        dir = name;
    }
    ~Scratch() { std::error_code ec; fs::remove_all(dir, ec); }
};

// The synthetic model: a sample below 128 is vertical probability, any other
// sample is horizontal probability.
float vertical(U8 c) { return c < 128 ? float(c)/127.f : 0.f; }
float horizontal(U8 c) { return c < 128 ? 0.f : float(c-128)/127.f; }
U8 quantize(float sum) { return U8(std::nearbyint(sum/8.f*255.f)); }
U8 level(float probability) { return U8(std::nearbyint(probability*255.f)); }

bool read_all(void* data, std::size_t count) {
    auto* p = static_cast<char*>(data);
    for (std::size_t done = 0; done < count;) {
        const auto n = ::read(0, p+done, count-done);
        if (n <= 0) return false;
        done += std::size_t(n);
    }
    return true;
}
bool write_all(const void* data, std::size_t count) {
    auto* p = static_cast<const char*>(data);
    for (std::size_t done = 0; done < count;) {
        const auto n = ::write(0, p+done, count-done);
        if (n <= 0) return false;
        done += std::size_t(n);
    }
    return true;
}

// Stand-in worker. Device "shift" predicts each sample from the sample that
// lies one border lower on every axis, so the result depends on the border.
int provider(char** argv) {
    const std::string device = argv[2], output_mode = argv[11];
    std::string mode;
    std::ifstream(argv[3]) >> mode;
    const std::size_t window = std::stoul(argv[6]), border = std::stoul(argv[7]);
    const std::size_t batch = std::stoul(argv[8]), core = window-2*border, half = core/2;
    if (mode == "fail") return 1;
    if (mode == "slow") sleep(2);
    if (!write_all("R", 1)) return 1;
    const std::size_t shift = device == "shift" ? border : 0;
    const bool both = output_mode == "both", ridge = output_mode == "nodes";
    std::vector<U8> input(window*window*window), full(2*core*core*core), pooled(2*half*half*half);
    U8 head[5];
    std::size_t batches = 0;
    while (read_all(head, 5)) {
        const std::size_t count = head[1] | head[2] << 8 | head[3] << 16 | std::size_t(head[4]) << 24;
        if (head[0] != 'B' || !count || count > batch) return 1;
        ++batches;
        std::vector<U8> reply;
        for (std::size_t i = 0; i < count; ++i) {
            if (!read_all(input.data(), input.size())) return 1;
            const auto sample = [&](std::size_t z, std::size_t y, std::size_t x) {
                return input[((border+z-shift)*window + border+y-shift)*window + border+x-shift];
            };
            if (ridge) {
                // A node is a sample whose family value is a maximum across the fibre.
                for (int family = 0; family < 2; ++family) {
                    std::vector<RidgeNode> nodes;
                    for (std::size_t z = border; z < border+core; ++z)
                        for (std::size_t y = border; y < border+core; ++y)
                            for (std::size_t x = border; x < border+core; ++x) {
                                const auto value = [&](long dz, long dy, long dx) {
                                    const U8 c = input[((z+dz)*window + y+dy)*window + x+dx];
                                    return family ? horizontal(c) : vertical(c);
                                };
                                const float centre = value(0, 0, 0);
                                const long lx = family ? 0 : 1, ly = family ? 1 : 0;
                                if (centre > .5f && centre >= value(0, -ly, -lx) && centre > value(0, ly, lx) &&
                                    centre >= value(-1, 0, 0) && centre > value(1, 0, 0))
                                    nodes.push_back({{float(x), float(y), float(z)},
                                                     {float(family), float(1-family), 0}, {0, 0, 1}, centre});
                            }
                    const std::uint32_t n = std::uint32_t(mode == "many" ? window*window*window+1 : nodes.size());
                    const auto* bytes = reinterpret_cast<const U8*>(&n);
                    reply.insert(reply.end(), bytes, bytes+4);
                    bytes = reinterpret_cast<const U8*>(nodes.data());
                    reply.insert(reply.end(), bytes, bytes+nodes.size()*sizeof(RidgeNode));
                }
                continue;
            }
            for (std::size_t z = 0; z < core; ++z)
                for (std::size_t y = 0; y < core; ++y)
                    for (std::size_t x = 0; x < core; ++x) {
                        const U8 c = sample(z, y, x);
                        full[(z*core+y)*core+x] = level(vertical(c));
                        full[((core+z)*core+y)*core+x] = level(horizontal(c));
                    }
            for (std::size_t z = 0; z < half; ++z)
                for (std::size_t y = 0; y < half; ++y)
                    for (std::size_t x = 0; x < half; ++x) {
                        float v = 0, h = 0;
                        for (std::size_t dz = 0; dz < 2; ++dz)
                            for (std::size_t dy = 0; dy < 2; ++dy)
                                for (std::size_t dx = 0; dx < 2; ++dx) {
                                    const U8 c = sample(2*z+dz, 2*y+dy, 2*x+dx);
                                    v += vertical(c);
                                    h += horizontal(c);
                                }
                        pooled[(z*half+y)*half+x] = quantize(v);
                        pooled[((half+z)*half+y)*half+x] = quantize(h);
                    }
            if (both) reply.insert(reply.end(), full.begin(), full.end());
            reply.insert(reply.end(), pooled.begin(), pooled.end());
        }
        if (mode == "short") reply.resize(reply.size()/2);
        if (!write_all("Y", 1) || !write_all(reply.data(), reply.size())) return 1;
        if (mode == "short") return 0;
    }
    // Seconds per stage, as the real worker leaves them. "untimed" leaves a broken file.
    std::ofstream(fs::path(argv[4])/("timing-"+std::to_string(getpid())+".json"))
        << (mode == "untimed" ? "{" : R"({"batches":)"+std::to_string(batches)+
            R"(,"windows":0,"seconds":{"network":0.25,"reply":0.5}})");
    return 0;
}

struct Volume {
    std::size_t nz, ny, nx;
    std::vector<U8> data;
    U8 at(std::size_t z, std::size_t y, std::size_t x) const { return data[(z*ny+y)*nx+x]; }
};

// numpy.pad(mode="reflect")
std::size_t mirror(long i, std::size_t n) {
    if (n == 1) return 0;
    const long period = 2*(long(n)-1);
    long m = i%period;
    if (m < 0) m += period;
    return std::size_t(m >= long(n) ? period-m : m);
}

// Crossed fibre layers at source pitch: vertical fibres run along Y at
// X = 8 + 12 k, horizontal fibres run along X at Y = 8 + 12 k. Samples from
// `air` on X are zero.
Volume scene(std::size_t nz, std::size_t ny, std::size_t nx, std::size_t air) {
    Volume v{nz, ny, nx, {}};
    v.data.resize(nz*ny*nx);
    const auto tube = [](double lateral, double normal) {
        return .9*std::exp(-lateral*lateral/8.-normal*normal/5.12);
    };
    for (std::size_t z = 0; z < nz; ++z)
        for (std::size_t y = 0; y < ny; ++y)
            for (std::size_t x = 0; x < std::min(nx, air); ++x) {
                double a = 0, b = 0;
                for (int layer = 16; layer < int(nz); layer += 16)
                    for (int lane = 8; lane < int(air); lane += 12) a = std::max(a, tube(double(x)-lane, double(z)-layer));
                for (int layer = 8; layer < int(nz); layer += 16)
                    for (int lane = 8; lane < int(ny); lane += 12) b = std::max(b, tube(double(y)-lane, double(z)-layer));
                v.data[(z*ny+y)*nx+x] = a >= b ? U8(std::lround(a*127)) : U8(128+std::lround(b*127));
            }
    return v;
}

struct Fibre {
    int family;
    std::vector<std::array<float,3>> points;
    bool operator<(const Fibre& o) const { return std::tie(family, points) < std::tie(o.family, o.points); }
};
std::vector<Fibre> read_fibres(const Path& file) {
    std::ifstream in(file, std::ios::binary);
    char magic[8];
    check(bool(in.read(magic, 8)) && !std::memcmp(magic, "SPZFIBR1", 8), "fibre file magic");
    std::vector<Fibre> out;
    for (char family; in.read(&family, 1);) {
        std::uint32_t n = 0;
        check(bool(in.read(reinterpret_cast<char*>(&n), 4)) && n >= 2 && (family == 0 || family == 1),
              "fibre record header");
        Fibre f{family, std::vector<std::array<float,3>>(n)};
        check(bool(in.read(reinterpret_cast<char*>(f.points.data()), std::streamsize(12)*n)), "fibre points");
        out.push_back(std::move(f));
    }
    return out;
}
double length(const std::vector<Fibre>& fibres) {
    double sum = 0;
    for (const auto& f : fibres)
        for (std::size_t i = 1; i < f.points.size(); ++i)
            sum += std::hypot(f.points[i][0]-f.points[i-1][0], f.points[i][1]-f.points[i-1][1],
                              f.points[i][2]-f.points[i-1][2]);
    return sum;
}

using Triple = std::array<std::size_t,3>;

// Trace the selection directly: pool and scale it as the stand-in worker does
// window by window, with reflected samples outside the selection.
std::vector<Fibre> reference(const Volume& v, Triple lo, Triple size, long shift, bool lock,
                             bool source_check = true, Vec pitch = {8, 8, 8}) {
    const Shape cells{size[0]/2, size[1]/2, size[2]/2};
    const auto count = cells[0]*cells[1]*cells[2];
    std::vector<U8> maps(2*count), source(16*count);
    const auto sample = [&](long z, long y, long x) {
        return v.at(lo[0]+mirror(z-shift, size[0]), lo[1]+mirror(y-shift, size[1]), lo[2]+mirror(x-shift, size[2]));
    };
    for (std::size_t z = 0; z < 2*cells[0]; ++z)
        for (std::size_t y = 0; y < 2*cells[1]; ++y)
            for (std::size_t x = 0; x < 2*cells[2]; ++x) {
                const U8 c = sample(long(z), long(y), long(x));
                const auto at = (z*2*cells[1]+y)*2*cells[2]+x;
                source[at] = level(vertical(c));
                source[8*count+at] = level(horizontal(c));
            }
    for (std::size_t z = 0; z < cells[0]; ++z)
        for (std::size_t y = 0; y < cells[1]; ++y)
            for (std::size_t x = 0; x < cells[2]; ++x) {
                float a = 0, b = 0;
                for (long dz = 0; dz < 2; ++dz)
                    for (long dy = 0; dy < 2; ++dy)
                        for (long dx = 0; dx < 2; ++dx) {
                            const U8 c = sample(long(2*z)+dz, long(2*y)+dy, long(2*x)+dx);
                            a += vertical(c);
                            b += horizontal(c);
                        }
                maps[(z*cells[1]+y)*cells[2]+x] = quantize(a);
                maps[count+(z*cells[1]+y)*cells[2]+x] = quantize(b);
            }
    SheetLock rules;
    rules.enabled = lock;
    const Geometry g{{pitch[0]*double(lo[2]), pitch[1]*double(lo[1]), pitch[2]*double(lo[0])}, pitch};
    const auto traced = qual_lattice_curves(maps.data(), maps.data()+count, cells, g, 2, rules, 1,
                                            source_check ? source.data() : nullptr,
                                            source_check ? source.data()+8*count : nullptr);
    std::vector<Fibre> out;
    for (const auto& c : traced.curves) {
        Fibre f{c.family, {}};
        for (const auto& p : c.points)
            f.points.push_back({float(p[0]/pitch[0]), float(p[1]/pitch[1]), float(p[2]/pitch[2])});
        out.push_back(std::move(f));
    }
    return out;
}

void same(const std::vector<Fibre>& a, const std::vector<Fibre>& b, const char* why) {
    if (a.size() != b.size() || a.empty()) {
        std::cerr << a.size() << " fibres, expected " << b.size() << '\n';
        check(false, why);
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].family != b[i].family || a[i].points.size() != b[i].points.size()) {
            std::cerr << "fibre " << i << ": family " << a[i].family << '/' << b[i].family << ", "
                      << a[i].points.size() << '/' << b[i].points.size() << " points\n";
            check(false, why);
        }
        for (std::size_t k = 0; k < a[i].points.size(); ++k)
            for (int d = 0; d < 3; ++d)
                if (!(std::abs(a[i].points[k][d]-b[i].points[k][d]) < 1e-3f)) {
                    std::cerr << "fibre " << i << " point " << k << " axis " << d << ": "
                              << a[i].points[k][d] << '/' << b[i].points[k][d] << '\n';
                    check(false, why);
                }
    }
}

// The largest distance, in samples, from a point of `part` to the nearest
// point of the same family in `whole`.
double worst_distance(const std::vector<Fibre>& part, const std::vector<Fibre>& whole) {
    double worst = 0;
    for (const auto& f : part)
        for (const auto& p : f.points) {
            double best = 1e30;
            for (const auto& g : whole)
                if (g.family == f.family)
                    for (const auto& q : g.points)
                        best = std::min(best, double((p[0]-q[0])*(p[0]-q[0]) + (p[1]-q[1])*(p[1]-q[1])
                                                     + (p[2]-q[2])*(p[2]-q[2])));
            worst = std::max(worst, std::sqrt(best));
        }
    return worst;
}
bool repeated(const std::vector<Fibre>& fibres) {
    std::vector<std::array<float,3>> all;
    for (const auto& f : fibres) all.insert(all.end(), f.points.begin(), f.points.end());
    std::sort(all.begin(), all.end());
    return std::adjacent_find(all.begin(), all.end()) != all.end();
}

void write_npy(const Path& file, const Volume& v) {
    Array ct{{v.nz, v.ny, v.nx}, std::vector<double>(v.data.begin(), v.data.end())};
    save_array(file, ct, "|u1");
}

void cases(const Path& root, const Path& exe) {
    const auto v = scene(96, 128, 192, 128);
    write_npy(root/"ct.npy", v);
    // The same samples as an uncompressed Zarr array with nested chunk
    // directories. The writer omits air chunks.
    fs::create_directory(root/"ct.zarr");
    std::ofstream(root/"ct.zarr/.zarray") << R"({"zarr_format":2,"shape":[96,128,192],"chunks":[64,64,64],
        "dtype":"|u1","order":"C","filters":null,"compressor":null,"fill_value":0,"dimension_separator":"/"})";
    std::size_t omitted = 0;
    for (std::size_t cz = 0; cz < 2; ++cz)
        for (std::size_t cy = 0; cy < 2; ++cy)
            for (std::size_t cx = 0; cx < 3; ++cx) {
                std::vector<char> chunk(64*64*64, 0);
                bool any = false;
                for (std::size_t z = 0; z < 64 && 64*cz+z < v.nz; ++z)
                    for (std::size_t y = 0; y < 64; ++y)
                        for (std::size_t x = 0; x < 64; ++x) {
                            const U8 c = v.at(64*cz+z, 64*cy+y, 64*cx+x);
                            chunk[(z*64+y)*64+x] = char(c);
                            any |= c != 0;
                        }
                if (!any) { ++omitted; continue; }
                const auto dir = root/"ct.zarr"/std::to_string(cz)/std::to_string(cy);
                fs::create_directories(dir);
                std::ofstream(dir/std::to_string(cx), std::ios::binary).write(chunk.data(), std::streamsize(chunk.size()));
            }
    check(omitted == 4, "air chunks present");
    const auto weights = root/"weights";
    std::ofstream(weights) << "ok";
    const auto config = root/"fibres.json";
    int serial = 0;
    const auto run = [&](const std::string& body, const std::string& devices,
                         const std::string& spacing = "[8,8,8]") {
        std::ofstream(config) << R"({"schema":"sprezzatura-fibres-v1","spacing_xyz":)" << spacing << "," << body << "}";
        RunOptions options;
        options.output = root/("run"+std::to_string(serial++));
        options.binary_sha256 = "test";
        auto result = parse_json(fibre_stream(config, exe, weights, devices, options));
        check(result.at("status").str() == "TRACED", "fibre stream state");
        const auto receipt = read_json(result.at("receipt").str());
        check(receipt.at("status").str() == "TRACED" && !fs::exists(options.output/"stage") &&
              !fs::exists(options.output/"fibres.partial") &&
              receipt.at("worker_exit").str() == "clean", "fibre stream publication");
        return std::pair(read_fibres(result.at("fibres").str()), receipt);
    };
    const std::string ridge = R"("window":64,"border":16,"batch":5,"readers":3,)";
    const std::string small = R"("tracer":"qual",)"+ridge;
    const std::string one = R"("trace_block":512,"trace_halo":0,"tracers":1)";
    const Triple all{v.nz, v.ny, v.nx};
    // One trace block reproduces the direct trace of the pooled selection.
    for (bool lock : {false, true}) {
        const std::string tail = one + R"(,"sheet_lock":)" + (lock ? "true" : "false");
        const auto expected = reference(v, {0,0,0}, all, 0, lock);
        const auto [npy, receipt] = run(R"("ct":"ct.npy",)"+small+tail, "cpu,cpu");
        same(npy, expected, "stream differs from the direct lattice trace");
        check(receipt.at("windows").at("total").size_value() == 72 &&
              receipt.at("windows").at("air").size_value() == 12 &&
              receipt.at("windows").at("predicted").size_value() == 60 &&
              receipt.at("devices").size_value() == 2 &&
              receipt.at("absent_chunk_reads").size_value() == 0, "window accounting");
        const auto& stages = receipt.at("worker_stages");
        check(stages.at("workers").size_value() == 2 && stages.at("batches").size_value() >= 12 &&
              stages.at("seconds").at("network").number() == .5 &&
              stages.at("seconds").at("reply").number() == 1, "worker stage times");
        // The unpooled maps stay packed in memory: 60 cores of two families.
        check(receipt.at("source_maps").at("plain_bytes").size_value() == 60*2*32*32*32 &&
              receipt.at("source_maps").at("held_bytes").size_value() < 60*2*32*32*32/2, "packed source maps");
        check(receipt.at("fibre_totals").at("vertical").size_value() +
              receipt.at("fibre_totals").at("horizontal").size_value() == npy.size(), "fibre accounting");
        const auto [zarr, other] = run(R"("ct":"ct.zarr",)"+small+tail, "cpu");
        same(zarr, expected, "Zarr stream differs from the NPY stream");
        check(other.at("windows").at("air").size_value() == 12 &&
              other.at("absent_chunk_reads").size_value() > 0, "Zarr air windows");
        if (!lock) continue;
        // Fibre coordinates are sample indices: every fibre lies on its lane
        // and on its layer, and no coordinate leaves the scene.
        // A half-sample error in the lattice convention would move the mean
        // by 0.5; one tracing cell is two samples, so single points stay
        // within half a cell.
        double lane = 0, layer = 0, lane_sum = 0, layer_sum = 0, count = 0;
        for (const auto& f : npy)
            for (const auto& p : f.points) {
                const double across = (f.family ? p[1] : p[0])-8;
                const double z = f.family ? p[2]-8 : p[2];
                const double dl = across-12*std::round(across/12), dz = z-16*std::round(z/16);
                lane = std::max(lane, std::abs(dl)); layer = std::max(layer, std::abs(dz));
                lane_sum += dl; layer_sum += dz; ++count;
                check(p[0] > -1 && p[0] < 130 && p[1] > -1 && p[1] < 128 && p[2] > -1 && p[2] < 96,
                      "fibre outside the scene");
            }
        check(count > 0 && std::abs(lane_sum/count) < .2 && std::abs(layer_sum/count) < .2 &&
              lane < 1 && layer < 1, "fibre coordinates are not sample indices");
        // Without the source maps the blocks use the tracing lattice only.
        const auto [plain, third] = run(R"("ct":"ct.npy","source_check":false,)"+small+tail, "cpu");
        same(plain, reference(v, {0,0,0}, all, 0, true, false), "stream without the source check");
        check(!third.at("source_check").boolean() &&
              third.at("source_maps").at("plain_bytes").size_value() == 0, "source check receipt");
    }
    // The window border reaches the model, with reflected samples outside the selection.
    {
        const auto expected = reference(v, {0,0,0}, all, 16, true);
        const auto [fibres, receipt] = run(R"("ct":"ct.zarr",)"+small+one, "shift");
        same(fibres, expected, "window border or reflection");
        const auto plain = reference(v, {0,0,0}, all, 0, true);
        check(std::abs(length(fibres)-length(plain)) > 1 || fibres.size() != plain.size(),
              "shifted fixture does not depend on the border");
    }
    // An offset selection with shifted last windows and an odd size on each axis.
    for (const char* device : {"cpu", "shift"}) {
        const auto expected = reference(v, {1,2,3}, {93,125,119}, std::string(device) == "shift" ? 16 : 0, true);
        const auto [fibres, receipt] = run(R"("ct":{"path":"ct.zarr","lo":[1,2,3],"hi":[94,127,122]},)"+small+
                                           R"("trace_block":512,"trace_halo":0,"tracers":2)", device);
        same(fibres, expected, "offset selection");
        check(receipt.at("lo_zyx").dump() == "[1,2,3]" && receipt.at("shape_zyx").dump() == "[93,125,119]",
              "selection receipt");
    }
    // The physical pitch of each axis reaches the sheet lock in XYZ order.
    {
        const auto expected = reference(v, {0,0,0}, all, 0, true, true, {8, 11, 23});
        const auto [fibres, receipt] = run(R"("ct":"ct.npy",)"+small+one, "cpu", "[8,11,23]");
        same(fibres, expected, "anisotropic pitch");
        check(receipt.at("spacing_xyz").dump() == "[8,11,23]", "pitch receipt");
    }
    // Several blocks cut fibres at block faces and keep each point once.
    {
        const auto whole = reference(v, {0,0,0}, all, 0, true);
        const auto [fibres, receipt] = run(R"("ct":"ct.npy",)"+small+R"("trace_block":32,"trace_halo":16,"tracers":4)",
                                           "cpu");
        check(receipt.at("trace_blocks").size_value() == 12 &&
              receipt.at("empty_trace_blocks").size_value() == 4, "trace block plan");
        check(length(fibres) > .85*length(whole) && length(fibres) < 1.02*length(whole),
              "blocked trace lost or repeated fibres");
        check(worst_distance(fibres, whole) < .75 && !repeated(fibres), "blocked trace moved or repeated points");
    }
    // A tall selection holds more layers than the coordinator keeps. Rows
    // start, finish and release their layers while later layers are predicted.
    {
        const auto tall = scene(448, 64, 64, 64);
        write_npy(root/"tall.npy", tall);
        const auto whole = reference(tall, {0,0,0}, {448,64,64}, 0, true);
        const std::string plan = R"("tracer":"qual","ct":"tall.npy","window":64,"border":16,"trace_block":16,"trace_halo":8,)";
        auto [first, receipt] = run(plan+R"("batch":1,"readers":1,"tracers":1)", "cpu");
        check(receipt.at("trace_blocks").size_value() == 14*2*2, "tall block plan");
        check(length(first) > .8*length(whole) && length(first) < 1.02*length(whole) &&
              worst_distance(first, whole) < .75 && !repeated(first), "tall blocked trace");
        std::sort(first.begin(), first.end());
        // The fibres do not depend on the thread, batch or device counts.
        auto [second, other] = run(plan+R"("batch":7,"readers":4,"tracers":5)", "cpu,cpu,cpu");
        std::sort(second.begin(), second.end());
        same(second, first, "tall trace depends on the schedule");
        // Many readers still leave one tracer.
        auto [third, last] = run(plan+R"("readers":64)", "cpu");
        std::sort(third.begin(), third.end());
        same(third, first, "default tracer count");
        check(last.at("tracers").size_value() >= 1, "tracer receipt");
    }
    // The ridge tracer links the nodes that the worker measures. One block
    // gives the chains of all nodes of the selection.
    {
        std::array<std::vector<RidgeNode>,2> nodes;
        for (int family = 0; family < 2; ++family)
            for (std::size_t z = 0; z < v.nz; ++z)
                for (std::size_t y = 0; y < v.ny; ++y)
                    for (std::size_t x = 0; x < v.nx; ++x) {
                        const auto value = [&](long dz, long dy, long dx) {
                            const U8 c = v.at(mirror(long(z)+dz, v.nz), mirror(long(y)+dy, v.ny), mirror(long(x)+dx, v.nx));
                            return family ? horizontal(c) : vertical(c);
                        };
                        const float centre = value(0, 0, 0);
                        const long lx = family ? 0 : 1, ly = family ? 1 : 0;
                        if (centre > .5f && centre >= value(0, -ly, -lx) && centre > value(0, ly, lx) &&
                            centre >= value(-1, 0, 0) && centre > value(1, 0, 0))
                            nodes[family].push_back({{float(x), float(y), float(z)},
                                                     {float(family), float(1-family), 0}, {0, 0, 1}, centre});
                    }
        // Chains run in either direction. Start each at its lower end.
        const auto canonical = [](std::vector<Fibre> fibres) {
            for (auto& f : fibres)
                if (f.points.back() < f.points.front()) std::reverse(f.points.begin(), f.points.end());
            std::sort(fibres.begin(), fibres.end());
            return fibres;
        };
        std::vector<Fibre> expected;
        for (int family = 0; family < 2; ++family)
            for (const auto& chain : ridge_chains(nodes[family])) {
                Fibre f{family, {}};
                for (const auto i : chain) {
                    const auto& p = nodes[family][i].position;
                    f.points.push_back({p[0], p[1], p[2]});
                }
                if (f.points.size() > 19) expected.push_back(std::move(f)); // 150 micrometres at a pitch of 8
            }
        expected = canonical(std::move(expected));
        check(expected.size() > 60, "ridge fixture");
        for (bool lock : {false, true}) {
            auto [fibres, receipt] = run(R"("ct":"ct.zarr",)"+ridge+one+R"(,"sheet_lock":)"+(lock ? "true" : "false"),
                                         "cpu,cpu");
            same(canonical(fibres), expected, "ridge stream differs from the chains of all nodes");
            check(receipt.at("tracer").str() == "ridge" && !receipt.at("source_check").boolean() &&
                  receipt.at("ridge_nodes").size_value() == nodes[0].size()+nodes[1].size() &&
                  receipt.at("windows").at("predicted").size_value() == 60 &&
                  receipt.at("block_counters").at("consensus").size_value() == 0, "ridge receipt");
        }
        // An offset selection of odd size keeps source coordinates and each node once.
        {
            auto [fibres, receipt] = run(R"("ct":{"path":"ct.npy","lo":[1,2,3],"hi":[94,127,122]},)"+ridge+one, "cpu");
            check(worst_distance(fibres, expected) < 1e-3 && !repeated(fibres) &&
                  length(fibres) > .85*length(expected), "ridge offset selection");
        }
        // Pairs as sorted records of 32 bytes.
        const auto read_pairs = [&](int index) {
            std::ifstream in(root/("run"+std::to_string(index))/"pairs.bin", std::ios::binary);
            const std::string all((std::istreambuf_iterator<char>(in)), {});
            check(all.size() >= 8 && all.substr(0, 8) == "SPZPAIR1" && (all.size()-8)%32 == 0, "pair file");
            std::vector<std::string> records;
            for (std::size_t at = 8; at < all.size(); at += 32) records.push_back(all.substr(at, 32));
            std::sort(records.begin(), records.end());
            return records;
        };
        // Several blocks join the chains at block faces and give the fibres and pairs of one block.
        auto [whole, single] = run(R"("ct":"ct.npy",)"+ridge+one+R"(,"pair_lags_um":[100,250])", "cpu");
        const auto whole_pairs = read_pairs(serial-1);
        same(canonical(whole), expected, "ridge stream with pair lags");
        {
            const auto& counts = single.at("pairs").at("counts").array();
            check(single.at("block_faces").at("joined").size_value() == 0 &&
                  single.at("block_faces").at("open_ends").size_value() == 0 && counts.size() == 2 &&
                  counts[0].size_value() > counts[1].size_value() && counts[1].size_value() > 0 &&
                  counts[0].size_value()+counts[1].size_value() == whole_pairs.size() &&
                  single.at("pairs_bytes").size_value() == 8+32*whole_pairs.size(), "pair receipt");
            // Both points of a pair are points of one fibre, at least one lag apart, with a weight in [0, 1].
            for (const auto& record : whole_pairs) {
                float v[7];
                std::uint32_t tag;
                std::memcpy(v, record.data(), 28);
                std::memcpy(&tag, record.data()+28, 4);
                check((tag & 255) < 2 && (tag >> 8) < 2 && v[6] >= 0 && v[6] <= 1, "pair record");
                bool found = false;
                for (const auto& f : expected) {
                    if (f.family != int(tag & 255)) continue;
                    const auto a = std::find(f.points.begin(), f.points.end(), std::array<float,3>{v[0], v[1], v[2]});
                    const auto b = std::find(f.points.begin(), f.points.end(), std::array<float,3>{v[3], v[4], v[5]});
                    if (a == f.points.end() || b == f.points.end()) continue;
                    found = std::abs(b-a)*8 >= ((tag >> 8) ? 250 : 100);
                    break;
                }
                check(found, "pair points");
            }
        }
        auto [blocks, receipt] = run(R"("ct":"ct.npy",)"+ridge+R"("trace_block":32,"trace_halo":16,"tracers":4,"pair_lags_um":[100,250])", "cpu");
        check(receipt.at("trace_blocks").size_value() == 12, "ridge block plan");
        same(canonical(blocks), expected, "ridge blocks differ from the chains of all nodes");
        check(receipt.at("block_faces").at("joined").size_value() > 20 &&
              receipt.at("block_faces").at("open_ends").size_value() == 0 &&
              read_pairs(serial-1) == whole_pairs, "ridge block joins");
        {
            auto [none, bare] = run(R"("ct":"ct.npy",)"+ridge+one+R"(,"pair_lags_um":[])", "cpu");
            check(!fs::exists(root/("run"+std::to_string(serial-1))/"pairs.bin") && !bare.has("pairs_bytes") &&
                  !fs::exists(root/("run"+std::to_string(serial-1))/"pairs.partial"), "no pair lags");
        }
        auto [again, other] = run(R"("ct":"ct.npy","window":64,"border":16,"batch":2,"readers":1,"trace_block":32,"trace_halo":16,"tracers":1)",
                                  "cpu,cpu,cpu");
        same(canonical(again), canonical(blocks), "ridge stream depends on the schedule");
    }
    // Serial bridges attenuate pair weight multiplicatively across 2+ gaps while
    // keeping 0- and 1-bridge pair weights unchanged and preserving block invariance.
    {
        Volume bv{64, 64, 128, std::vector<U8>(64 * 64 * 128, 0)};
        const auto put_seg = [&](std::size_t y, std::size_t x0, std::size_t x1) {
            for (std::size_t x = x0; x <= x1; ++x)
                bv.data[(16 * 64 + y) * 128 + x] = 250;
        };
        put_seg(12, 4, 58); // 0 bridges
        put_seg(28, 4, 20);
        put_seg(29, 27, 58); // 1 bridge (dx=7, dy=1)
        put_seg(44, 4, 18);
        put_seg(45, 26, 39);
        put_seg(44, 47, 86); // 2 identical bridges (dx=8, dy=+1 then dy=-1), crossing x=64 boundary
        write_npy(root / "bridges.npy", bv);
        auto [b1, r1] = run(R"("ct":"bridges.npy",)" + ridge + R"("trace_block":512,"trace_halo":0,"tracers":1,"pair_lags_um":[380])",
                            "cpu");
        auto [b2, r2] = run(R"("ct":"bridges.npy",)" + ridge + R"("trace_block":32,"trace_halo":16,"tracers":4,"pair_lags_um":[380])",
                            "cpu");
        (void)b1;
        (void)b2;
        auto load_p = [&](int idx) {
            std::ifstream in(root / ("run" + std::to_string(idx)) / "pairs.bin", std::ios::binary);
            const std::string all((std::istreambuf_iterator<char>(in)), {});
            check(all.size() >= 8 && all.substr(0, 8) == "SPZPAIR1" && (all.size() - 8) % 32 == 0,
                  "bridge pairs file");
            std::vector<std::string> recs;
            for (std::size_t pos = 8; pos < all.size(); pos += 32) recs.push_back(all.substr(pos, 32));
            std::sort(recs.begin(), recs.end());
            return recs;
        };
        const auto p_multi = load_p(serial - 1);
        const auto p_single = load_p(serial - 2);
        check(p_multi == p_single && r1.at("block_faces").at("open_ends").size_value() == 0 &&
              r2.at("block_faces").at("open_ends").size_value() == 0,
              "bridge pairs changed across trace blocks");
        double w0 = -1, w1 = -1, w2 = -1;
        for (const auto& rec : p_single) {
            float v[7];
            std::memcpy(v, rec.data(), 28);
            const double ymid = 0.5 * (double(v[1]) + double(v[4]));
            if (std::abs(ymid - 12.0) < 2.0) w0 = v[6];
            else if (std::abs(ymid - 28.5) < 2.0) w1 = v[6];
            else if (std::abs(ymid - 44.5) < 2.0 && std::min(v[0], v[3]) < 15.0f &&
                     std::max(v[0], v[3]) > 47.0f)
                w2 = v[6];
        }
        check(std::abs(w0 - 1.0) < 1e-5 && w1 > 0.25 && w1 < 0.99 &&
              w2 > 0.25 && w2 < w1 - 0.05 && std::abs(w2 - w1 * w1) < 0.08,
              "multiplicative serial bridge survival weight mismatch");
    }
    const auto refuse = [&](const std::string& body, const Path& worker, const Path& file) {
        std::ofstream(config) << R"({"schema":"sprezzatura-fibres-v1","spacing_xyz":[8,8,8],"ct":"ct.npy",)"
                              << small << body << "}";
        RunOptions options;
        options.output = root/("run"+std::to_string(serial++));
        reject([&] { fibre_stream(config, worker, file, "cpu", options); });
    };
    refuse(R"("trace_block":512,"unknown":1)", exe, weights);
    refuse(R"("trace_block":512,"window":100)", exe, weights);
    refuse(R"("trace_block":512,"border":15)", exe, weights);
    refuse(R"("trace_block":512,"precision":"fp16")", exe, weights);
    refuse(R"("trace_block":400,"trace_halo":128)", exe, weights);
    refuse(R"("trace_block":512)", "relative-worker", weights);
    // The ridge tracer needs eight border samples and one pitch on all axes.
    const auto refuse_ridge = [&](const std::string& body, const std::string& spacing, const Path& file) {
        std::ofstream(config) << R"({"schema":"sprezzatura-fibres-v1","ct":"ct.npy","spacing_xyz":)" << spacing << "," << body << "}";
        RunOptions options;
        options.output = root/("run"+std::to_string(serial++));
        reject([&] { fibre_stream(config, exe, file, "cpu", options); });
    };
    refuse_ridge(R"("window":64,"border":16,"tracer":"other")", "[8,8,8]", weights);
    refuse_ridge(R"("window":64,"border":4)", "[8,8,8]", weights);
    refuse_ridge(R"("window":64,"border":16)", "[8,8,9]", weights);
    refuse_ridge(R"("window":64,"border":16,"pair_lags_um":[250,250])", "[8,8,8]", weights);
    refuse_ridge(R"("window":64,"border":16,"pair_lags_um":[8])", "[8,8,8]", weights);
    refuse_ridge(R"("window":64,"border":16,"tracer":"qual","pair_lags_um":[250])", "[8,8,8]", weights);
    // A worker that announces more nodes than a window has samples fails the run.
    std::ofstream(root/"many") << "many";
    refuse_ridge(R"("window":64,"border":16)", "[8,8,8]", root/"many");
    // A failed start and a short reply both stop the run.
    std::ofstream(root/"fail") << "fail";
    refuse(R"("trace_block":512)", exe, root/"fail");
    std::ofstream(root/"short") << "short";
    refuse(R"("trace_block":512)", exe, root/"short");
    // An existing output directory is never reused.
    {
        std::ofstream(config) << R"({"schema":"sprezzatura-fibres-v1","spacing_xyz":[8,8,8],"ct":"ct.npy"})";
        RunOptions options;
        options.output = root/"run0";
        reject([&] { fibre_stream(config, exe, weights, "cpu", options); });
    }
    // A broken stage-time file leaves the run valid and the receipt without the times.
    {
        std::ofstream(root/"untimed") << "untimed";
        std::ofstream(config) << R"({"schema":"sprezzatura-fibres-v1","spacing_xyz":[8,8,8],"ct":"ct.npy",)"
                              << small << R"("trace_block":512})";
        RunOptions options;
        options.output = root/"untimed-run";
        options.binary_sha256 = "test";
        const auto result = parse_json(fibre_stream(config, exe, root/"untimed", "cpu", options));
        check(result.at("status").str() == "TRACED" &&
              !read_json(result.at("receipt").str()).has("worker_stages"), "broken stage times");
    }
    // A stop request ends the run without a receipt, also while the model loads.
    std::ofstream(root/"slow") << "slow";
    for (int after : {40, 0}) {
        std::ofstream(config) << R"({"schema":"sprezzatura-fibres-v1","spacing_xyz":[8,8,8],"ct":"ct.npy",)"
                              << small << R"("trace_block":32,"trace_halo":16})";
        RunOptions options;
        options.output = root/("stopped"+std::to_string(after));
        std::atomic<int> calls{0};
        options.stop = [&] { return ++calls > after; };
        const auto result = parse_json(fibre_stream(config, exe, after ? weights : root/"slow", "cpu", options));
        check(result.at("status").str() == "STOPPED" && !fs::exists(options.output/"fibres.json") &&
              !fs::exists(options.output/"fibres.bin"), "stop request");
    }
}

} // namespace

int main(int argc, char** argv) try {
    if (argc == 12 && std::string(argv[5]) == "--stream") return provider(argv);
    check(argc == 1, "unknown test arguments");
    Scratch root;
    cases(root.dir, fs::canonical(argv[0]));
    return 0;
} catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
