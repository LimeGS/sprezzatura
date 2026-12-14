#include "wf/fibre_stream.hpp"
#include "wf/arrays.hpp"
#include "wf/json.hpp"
#include "wf/qual.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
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

// Stand-in worker. Device "shift" predicts each cell from the samples that lie
// one border lower on every axis, so the result depends on the window border.
int provider(char** argv) {
    const std::string device = argv[2];
    std::string mode;
    std::ifstream(argv[3]) >> mode;
    const std::size_t window = std::stoul(argv[6]), border = std::stoul(argv[7]);
    const std::size_t batch = std::stoul(argv[8]), half = (window-2*border)/2;
    if (mode == "fail") return 1;
    if (!write_all("R", 1)) return 1;
    const std::size_t shift = device == "shift" ? border : 0;
    std::vector<U8> input(window*window*window), output(2*half*half*half);
    U8 head[5];
    while (read_all(head, 5)) {
        const std::size_t count = head[1] | head[2] << 8 | head[3] << 16 | std::size_t(head[4]) << 24;
        if (head[0] != 'B' || !count || count > batch) return 1;
        std::vector<U8> reply;
        for (std::size_t i = 0; i < count; ++i) {
            if (!read_all(input.data(), input.size())) return 1;
            for (std::size_t z = 0; z < half; ++z)
                for (std::size_t y = 0; y < half; ++y)
                    for (std::size_t x = 0; x < half; ++x) {
                        float v = 0, h = 0;
                        for (std::size_t dz = 0; dz < 2; ++dz)
                            for (std::size_t dy = 0; dy < 2; ++dy)
                                for (std::size_t dx = 0; dx < 2; ++dx) {
                                    const U8 c = input[((border+2*z+dz-shift)*window + border+2*y+dy-shift)*window
                                                       + border+2*x+dx-shift];
                                    v += vertical(c);
                                    h += horizontal(c);
                                }
                        output[(z*half+y)*half+x] = quantize(v);
                        output[((half+z)*half+y)*half+x] = quantize(h);
                    }
            reply.insert(reply.end(), output.begin(), output.end());
        }
        if (mode == "short") reply.resize(reply.size()/2);
        if (!write_all("Y", 1) || !write_all(reply.data(), reply.size())) return 1;
        if (mode == "short") return 0;
    }
    return 0;
}

struct Volume {
    std::size_t nz, ny, nx;
    std::vector<U8> data;
    U8 at(long z, long y, long x) const {
        z = std::clamp(z, 0L, long(nz)-1);
        y = std::clamp(y, 0L, long(ny)-1);
        x = std::clamp(x, 0L, long(nx)-1);
        return data[(std::size_t(z)*ny+std::size_t(y))*nx+std::size_t(x)];
    }
};

// Crossed fibre layers at source pitch. The high X part is air.
Volume scene() {
    Volume v{96, 128, 192, {}};
    v.data.resize(v.nz*v.ny*v.nx);
    const auto tube = [](double lateral, double normal) {
        return .9*std::exp(-lateral*lateral/8.-normal*normal/5.12);
    };
    for (std::size_t z = 0; z < v.nz; ++z)
        for (std::size_t y = 0; y < v.ny; ++y)
            for (std::size_t x = 0; x < 128; ++x) {
                double a = 0, b = 0;
                for (int layer : {16, 32, 48, 64, 80})
                    for (int lane = 8; lane < 128; lane += 12) a = std::max(a, tube(double(x)-lane, double(z)-layer));
                for (int layer : {8, 24, 40, 56, 72, 88})
                    for (int lane = 8; lane < int(v.ny); lane += 12) b = std::max(b, tube(double(y)-lane, double(z)-layer));
                v.data[(z*v.ny+y)*v.nx+x] = a >= b ? U8(std::lround(a*127)) : U8(128+std::lround(b*127));
            }
    return v;
}

struct Fibre {
    int family;
    std::vector<std::array<float,3>> points;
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

const double pitch = 8;

// Pool the selection directly, as the stand-in worker does window by window.
std::vector<Fibre> reference(const Volume& v, std::array<std::size_t,3> lo, std::array<std::size_t,3> size,
                             long shift, bool lock) {
    const Shape cells{size[0]/2, size[1]/2, size[2]/2};
    const auto count = cells[0]*cells[1]*cells[2];
    std::vector<U8> maps(2*count);
    // The stream repeats the edges of the selection, not of the whole source.
    const auto sample = [&](long z, long y, long x) {
        return v.at(long(lo[0])+std::clamp(z, 0L, long(size[0])-1), long(lo[1])+std::clamp(y, 0L, long(size[1])-1),
                    long(lo[2])+std::clamp(x, 0L, long(size[2])-1));
    };
    for (std::size_t z = 0; z < cells[0]; ++z)
        for (std::size_t y = 0; y < cells[1]; ++y)
            for (std::size_t x = 0; x < cells[2]; ++x) {
                float a = 0, b = 0;
                for (long dz = 0; dz < 2; ++dz)
                    for (long dy = 0; dy < 2; ++dy)
                        for (long dx = 0; dx < 2; ++dx) {
                            const U8 c = sample(long(2*z)+dz-shift, long(2*y)+dy-shift, long(2*x)+dx-shift);
                            a += vertical(c);
                            b += horizontal(c);
                        }
                maps[(z*cells[1]+y)*cells[2]+x] = quantize(a);
                maps[count+(z*cells[1]+y)*cells[2]+x] = quantize(b);
            }
    SheetLock rules;
    rules.enabled = lock;
    const Geometry g{{pitch*double(lo[2]), pitch*double(lo[1]), pitch*double(lo[0])}, {pitch, pitch, pitch}};
    const auto traced = qual_lattice_curves(maps.data(), maps.data()+count, cells, g, 2, rules, 1);
    std::vector<Fibre> out;
    for (const auto& c : traced.curves) {
        Fibre f{c.family, {}};
        for (const auto& p : c.points) f.points.push_back({float(p[0]/pitch), float(p[1]/pitch), float(p[2]/pitch)});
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

void cases(const Path& root, const Path& exe) {
    const auto v = scene();
    {
        Array ct{{v.nz, v.ny, v.nx}, std::vector<double>(v.data.begin(), v.data.end())};
        save_array(root/"ct.npy", ct, "|u1");
    }
    // The same samples as an uncompressed Zarr array. The writer omits air chunks.
    fs::create_directory(root/"ct.zarr");
    std::ofstream(root/"ct.zarr/.zarray") << R"({"zarr_format":2,"shape":[96,128,192],"chunks":[64,64,64],
        "dtype":"|u1","order":"C","filters":null,"compressor":null,"fill_value":0})";
    std::size_t omitted = 0;
    for (std::size_t cz = 0; cz < 2; ++cz)
        for (std::size_t cy = 0; cy < 2; ++cy)
            for (std::size_t cx = 0; cx < 3; ++cx) {
                std::vector<char> chunk(64*64*64, 0);
                bool any = false;
                for (std::size_t z = 0; z < 64 && 64*cz+z < v.nz; ++z)
                    for (std::size_t y = 0; y < 64; ++y)
                        for (std::size_t x = 0; x < 64; ++x) {
                            const U8 c = v.data[((64*cz+z)*v.ny+64*cy+y)*v.nx+64*cx+x];
                            chunk[(z*64+y)*64+x] = char(c);
                            any |= c != 0;
                        }
                if (!any) { ++omitted; continue; }
                std::ofstream(root/"ct.zarr"/(std::to_string(cz)+"."+std::to_string(cy)+"."+std::to_string(cx)),
                              std::ios::binary).write(chunk.data(), std::streamsize(chunk.size()));
            }
    check(omitted == 4, "air chunks present");
    const auto weights = root/"weights";
    std::ofstream(weights) << "ok";
    const auto config = root/"fibres.json";
    int serial = 0;
    const auto run = [&](const std::string& body, const std::string& devices) {
        std::ofstream(config) << R"({"schema":"sprezzatura-fibres-v1","spacing_xyz":[8,8,8],)" << body << "}";
        RunOptions options;
        options.output = root/("run"+std::to_string(serial++));
        options.binary_sha256 = "test";
        auto result = parse_json(fibre_stream(config, exe, weights, devices, options));
        check(result.at("status").str() == "TRACED", "fibre stream state");
        const auto receipt = read_json(result.at("receipt").str());
        check(receipt.at("status").str() == "TRACED" && !fs::exists(options.output/"stage") &&
              !fs::exists(options.output/"fibres.partial"), "fibre stream publication");
        return std::pair(read_fibres(result.at("fibres").str()), receipt);
    };
    const std::string small = R"("window":64,"border":16,"batch":5,"readers":3,)";
    // One trace block reproduces the direct trace of the pooled selection.
    for (bool lock : {false, true}) {
        const std::string tail = std::string(R"("trace_block":512,"trace_halo":0,"tracers":1,"sheet_lock":)")
                               + (lock ? "true" : "false");
        const auto expected = reference(v, {0,0,0}, {v.nz, v.ny, v.nx}, 0, lock);
        const auto [npy, receipt] = run(R"("ct":"ct.npy",)"+small+tail, "cpu,cpu");
        same(npy, expected, "stream differs from the direct lattice trace");
        check(receipt.at("windows").at("total").size_value() == 72 &&
              receipt.at("windows").at("air").size_value() == 12 &&
              receipt.at("windows").at("predicted").size_value() == 60 &&
              receipt.at("devices").size_value() == 2, "window accounting");
        check(receipt.at("fibre_totals").at("vertical").size_value() +
              receipt.at("fibre_totals").at("horizontal").size_value() == npy.size(), "fibre accounting");
        const auto [zarr, other] = run(R"("ct":"ct.zarr",)"+small+tail, "cpu");
        same(zarr, expected, "Zarr stream differs from the NPY stream");
        check(other.at("windows").at("air").size_value() == 12, "Zarr air windows");
    }
    // The window border reaches the model, with repeated edge samples.
    {
        const auto expected = reference(v, {0,0,0}, {v.nz, v.ny, v.nx}, 16, true);
        const auto [fibres, receipt] = run(R"("ct":"ct.zarr",)"+small+R"("trace_block":512,"trace_halo":0,"tracers":1)",
                                           "shift");
        same(fibres, expected, "window border or edge replication");
        const auto plain = reference(v, {0,0,0}, {v.nz, v.ny, v.nx}, 0, true);
        check(std::abs(length(fibres)-length(plain)) > 1 || fibres.size() != plain.size(),
              "shifted fixture does not depend on the border");
    }
    // An offset selection with incomplete windows and an odd size on each axis.
    {
        const auto expected = reference(v, {1,2,3}, {93,125,119}, 0, true);
        const auto [fibres, receipt] = run(R"("ct":{"path":"ct.zarr","lo":[1,2,3],"hi":[94,127,122]},)"+small+
                                           R"("trace_block":512,"trace_halo":0,"tracers":2)", "cpu");
        same(fibres, expected, "offset selection");
        check(receipt.at("lo_zyx").dump() == "[1,2,3]" && receipt.at("shape_zyx").dump() == "[93,125,119]",
              "selection receipt");
    }
    // Several blocks cut fibres at block faces and keep each point once.
    {
        const auto whole = reference(v, {0,0,0}, {v.nz, v.ny, v.nx}, 0, true);
        const auto [fibres, receipt] = run(R"("ct":"ct.npy",)"+small+R"("trace_block":32,"trace_halo":16,"tracers":4)",
                                           "cpu");
        check(receipt.at("trace_blocks").size_value() == 12 &&
              receipt.at("empty_trace_blocks").size_value() == 4, "trace block plan");
        check(length(fibres) > .85*length(whole) && length(fibres) < 1.05*length(whole),
              "blocked trace lost or repeated fibres");
        for (const auto& f : fibres)
            for (const auto& p : f.points)
                check(p[0] > -1 && p[0] < 130 && p[1] > -1 && p[1] < 128 && p[2] > -1 && p[2] < 96,
                      "fibre outside the scene");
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
    refuse(R"("trace_block":600,"trace_halo":64)", exe, weights);
    refuse(R"("trace_block":512)", "relative-worker", weights);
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
    // A stop request ends the run without a receipt.
    {
        std::ofstream(config) << R"({"schema":"sprezzatura-fibres-v1","spacing_xyz":[8,8,8],"ct":"ct.npy",)"
                              << small << R"("trace_block":32,"trace_halo":16})";
        RunOptions options;
        options.output = root/"stopped";
        std::atomic<int> calls{0};
        options.stop = [&] { return ++calls > 40; };
        const auto result = parse_json(fibre_stream(config, exe, weights, "cpu", options));
        check(result.at("status").str() == "STOPPED" && !fs::exists(options.output/"fibres.json") &&
              !fs::exists(options.output/"fibres.bin"), "stop request");
    }
}

} // namespace

int main(int argc, char** argv) try {
    if (argc == 11 && std::string(argv[5]) == "--stream") return provider(argv);
    check(argc == 1, "unknown test arguments");
    Scratch root;
    cases(root.dir, fs::canonical(argv[0]));
    return 0;
} catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
