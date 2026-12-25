#include "wf/winding_stream.hpp"
#include "wf/arrays.hpp"
#include "wf/pipeline.hpp"
#include "wf/json.hpp"

#include "../src/workflow/stream_devices.hpp"
#include "wf/prepare_grid.hpp"
#include "../src/workflow/read_pool.hpp"
#include <chrono>
#include <zlib.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <unistd.h>

namespace {
namespace fs = std::filesystem;
using namespace wf::flow;
using U8 = unsigned char;
using Index = std::size_t;

void check(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}
template<typename F> void reject(F f, const char* what) {
    try { f(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error(std::string("expected winding stream refusal: ") + what);
}
struct Scratch {
    Path dir;
    Scratch() {
        auto name = (fs::temp_directory_path()/"wf-winding-XXXXXX").string();
        check(mkdtemp(name.data()), "scratch");
        dir = name;
    }
    ~Scratch() { std::error_code ec; fs::remove_all(dir, ec); }
};

bool read_all(void* data, Index count) {
    auto* p = static_cast<char*>(data);
    for (Index done = 0; done < count;) {
        const auto n = ::read(0, p+done, count-done);
        if (n <= 0) return false;
        done += Index(n);
    }
    return true;
}
bool write_all(const void* data, Index count) {
    auto* p = static_cast<const char*>(data);
    for (Index done = 0; done < count;) {
        const auto n = ::write(0, p+done, count-done);
        if (n <= 0) return false;
        done += Index(n);
    }
    return true;
}

// --- a minimal uncompressed NPZ writer for the stand-in worker -------------------------

void put(std::string& out, std::uint64_t v, int bytes) {
    for (int b = 0; b < bytes; ++b) out.push_back(char(v >> (8*b)));
}

std::string npy(const std::string& descr, const std::vector<Index>& shape, const void* data, Index bytes) {
    std::string dims;
    for (auto n : shape) dims += std::to_string(n) + ", ";
    std::string header = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': (" + dims + "), }";
    while ((10 + header.size() + 1) % 64) header.push_back(' ');
    header.push_back('\n');
    std::string out("\x93NUMPY\x01\x00", 8);
    put(out, header.size(), 2);
    out += header;
    out.append(static_cast<const char*>(data), bytes);
    return out;
}

std::string npz(const std::vector<std::pair<std::string,std::string>>& members) {
    std::string out, central;
    for (const auto& [key, body] : members) {
        const std::string name = key + ".npy";
        const auto crc = crc32(0, reinterpret_cast<const Bytef*>(body.data()), uInt(body.size()));
        const auto offset = out.size();
        put(out, 0x04034b50, 4); put(out, 20, 2); put(out, 0, 2); put(out, 0, 2);
        put(out, 0, 2); put(out, 0, 2); put(out, crc, 4); put(out, body.size(), 4);
        put(out, body.size(), 4); put(out, name.size(), 2); put(out, 0, 2);
        out += name;
        out += body;
        put(central, 0x02014b50, 4); put(central, 20, 2); put(central, 20, 2); put(central, 0, 2);
        put(central, 0, 2); put(central, 0, 2); put(central, 0, 2); put(central, crc, 4);
        put(central, body.size(), 4); put(central, body.size(), 4); put(central, name.size(), 2);
        put(central, 0, 2); put(central, 0, 2); put(central, 0, 2); put(central, 0, 2);
        put(central, 0, 4); put(central, offset, 4);
        central += name;
    }
    const auto at = out.size();
    out += central;
    put(out, 0x06054b50, 4); put(out, 0, 2); put(out, 0, 2); put(out, members.size(), 2);
    put(out, members.size(), 2); put(out, central.size(), 4); put(out, at, 4); put(out, 0, 2);
    return out;
}

// The synthetic model reads the CT as phase. Probability is CT/255 and the
// normal is the CT gradient. On device "flip" some windows (picked by a
// coarse hash of their bytes) come out turned over; the host must undo it.
std::string reduce(const std::vector<U8>& ct, const Index shape[3], Index ratio, bool air, bool flip,
                   const std::string& mode) {
    Index nodes[3];
    for (int d = 0; d < 3; ++d) nodes[d] = (shape[d]+ratio-1)/ratio;
    const Index count = nodes[0]*nodes[1]*nodes[2];
    std::vector<float> prob(count), phase(count), normal(3*count), feather(count, 1.f);
    std::vector<double> grad(3*count);
    Index sum = 0;
    for (auto c : ct) sum += c;
    const float s = flip && (sum / 997) % 2 ? -1.f : 1.f;
    const auto at = [&](Index z, Index y, Index x) {
        return double(ct[(std::min(z, shape[0]-1)*shape[1] + std::min(y, shape[1]-1))*shape[2] +
                         std::min(x, shape[2]-1)]);
    };
    Index i = 0;
    for (Index z = 0; z < nodes[0]; ++z)
        for (Index y = 0; y < nodes[1]; ++y)
            for (Index x = 0; x < nodes[2]; ++x, ++i) {
                if (air) continue;
                const Index vz = z*ratio, vy = y*ratio, vx = x*ratio;
                const double c = at(vz, vy, vx);
                const double g[3]{at(vz, vy, vx+1) - at(vz, vy, vx ? vx-1 : 0),
                                  at(vz, vy+1, vx) - at(vz, vy ? vy-1 : 0, vx),
                                  at(vz+1, vy, vx) - at(vz ? vz-1 : 0, vy, vx)};
                const double length = std::sqrt(g[0]*g[0] + g[1]*g[1] + g[2]*g[2]);
                prob[i] = float(c/255.);
                phase[i] = s*float(c);
                for (int d = 0; d < 3; ++d) {
                    grad[3*i+d] = s*g[d];
                    normal[3*i+d] = length > 0 ? float(s*g[d]/length) : 0.f;
                }
            }
    const std::vector<Index> scalar{nodes[0], nodes[1], nodes[2]};
    const std::vector<Index> vector{nodes[0], nodes[1], nodes[2], 3};
    std::vector<std::pair<std::string,std::string>> fields{
        {"surface_prob", npy("<f4", scalar, prob.data(), 4*count)},
        {"normal_xyz", npy("<f4", vector, normal.data(), 12*count)},
        {"phase", npy("<f4", scalar, phase.data(), 4*count)},
        {"grad_phi_xyz", npy("<f8", vector, grad.data(), 24*count)},
        {"feather", npy("<f4", scalar, feather.data(), 4*count)}};
    if (mode != "surface" && !(mode == "mixed" && air)) {
        const Index channels = mode == "scalar" ? 1 : mode == "width" && air ? 3 : 2;
        const std::vector<Index> embed{nodes[0], nodes[1], nodes[2], channels};
        std::vector<std::uint16_t> embedding(channels*count);
        if (mode == "nan") embedding.back() = 0x7e00; // last FP16, valid ZIP CRC
        fields.emplace_back("embedding", npy("<f2", embed, embedding.data(), 2*embedding.size()));
    }
    return npz(fields);
}

// Stand-in worker: argv = exe winding-surface DEVICE CHECKPOINT STAGE --stream
// RATIO SPACING INVALID BATCH ENGINE.
int provider(char** argv) {
    const std::string device = argv[2];
    std::string mode;
    std::ifstream(Path(argv[3]).parent_path()/"output-mode") >> mode;
    const Index ratio = std::stoul(argv[6]), batch = std::stoul(argv[9]);
    if (device == "fail" || fs::exists(Path(argv[3]).parent_path()/"deny-start")) return 1;
    if (!write_all("R", 1)) return 1;
    for (;;) {
        U8 head[5];
        if (!read_all(head, 1)) return 0;
        if (head[0] != 'B' || !read_all(head+1, 4)) return 1;
        const Index count = Index(head[1]) | Index(head[2]) << 8;
        if (!count || count > batch) return 1;
        std::string reply("Y");
        for (Index w = 0; w < count; ++w) {
            std::uint32_t meta[4];
            if (!read_all(meta, 16)) return 1;
            const Index shape[3]{meta[0], meta[1], meta[2]};
            std::vector<U8> ct(shape[0]*shape[1]*shape[2]);
            if (!read_all(ct.data(), ct.size())) return 1;
            const auto archive = reduce(ct, shape, ratio, meta[3] == 1, device == "flip", mode);
            if (mode == "nan" || mode == "scalar") mode.clear(); // one faulty reply
            put(reply, archive.size(), 8);
            reply += archive;
        }
        if (!write_all(reply.data(), reply.size())) return 1;
    }
}

constexpr Index Z = 96, Y = 80, X = 80, ratio = 2, window = 32;

// Radial CT about the volume axis; zero (invalid) above z 64.
void write_ct(const Path& root, bool changed = false) {
    Array ct;
    ct.shape = {Z, Y, X};
    ct.data.resize(Z*Y*X);
    Index i = 0;
    for (Index z = 0; z < Z; ++z)
        for (Index y = 0; y < Y; ++y)
            for (Index x = 0; x < X; ++x, ++i) {
                const double r = std::hypot(double(x)-39.5, double(y)-39.5);
                ct.data[i] = z >= 64 ? 0. : std::round(10. + 3.*r);
            }
    if (changed) ct.data.front() = 11;
    fs::remove(root/"ct.npy");
    save_array(root/"ct.npy", ct, "|u1");
}

std::vector<Index> starts(Index extent) {
    std::vector<Index> out{0};
    while (out.back() + window < extent) out.push_back(std::min(out.back() + 24, extent - window));
    return out;
}

void write_plan(const Path& root) {
    fs::create_directories(root/"plan"/"winding-surface");
    std::string windows;
    const auto zs = starts(Z), ys = starts(Y), xs = starts(X);
    for (Index a = 0; a < zs.size(); ++a)
        for (Index b = 0; b < ys.size(); ++b)
            for (Index c = 0; c < xs.size(); ++c) {
                char id[64];
                std::snprintf(id, sizeof id, "w%04zu_%04zu_%04zu", a, b, c);
                if (!windows.empty()) windows += ",";
                windows += std::string(R"({"id":")") + id + R"(","lo_zyx":[)" + std::to_string(zs[a]) +
                           "," + std::to_string(ys[b]) + "," + std::to_string(xs[c]) +
                           R"(],"shape_zyx":[32,32,32]})";
            }
    std::ofstream(root/"plan"/"winding-surface"/"PLAN.json")
        << R"({"schema":"winding-surface-scroll-v1","recipe":"atlas-winding-scroll-reduced-v1",)"
        << R"("ratio":2,"window":32,"overlap":8,"batch":3,"compile":false,"invalid_value":0,)"
        << R"("air_max":null,"model_path":null,"voxel_spacing_um":8.0,"origin_xyz":[0,0,0],)"
        << R"("frame":"synthetic","windows":[)" << windows << "]}";
}

Json run(const Path& root, const Path& self, const std::string& devices, const std::string& config) {
    std::ofstream(root/"winding.json") << config;
    if (!fs::exists(root/"weights.pt")) std::ofstream(root/"weights.pt") << "synthetic";
    RunOptions o;
    o.output = root/"plan";
    o.binary_sha256 = std::string(64, '1');
    return parse_json(winding_stream(root/"winding.json", self, root/"weights.pt", devices, o));
}


// Field grids import the global manifest: tiles outside are skipped, the rest
// are cropped, and the stored signs, gradients and feathers are used.
Observations observe_box(const Path& root, Shape lo, Shape shape, const std::string& name) {
    Array ct;
    ct.shape = {shape[0], shape[1], shape[2]};
    ct.data.assign(shape[0]*shape[1]*shape[2], 0.);
    const auto dir = root/"plan"/"winding-surface";
    save_array(dir/(name+".npy"), ct, "|u1");
    const auto at = [](Index n) { return std::to_string(16*n); };
    std::ofstream(dir/(name+".json"))
        << R"({"schema":"sprezzatura-native-v1","frame":"synthetic","calibration":"radial",)"
        << R"("sheet_step":1,"grid":{"shape_zyx":[)"
        << shape[0] << "," << shape[1] << "," << shape[2] << R"(],"origin_xyz":[)"
        << at(lo[2]) << "," << at(lo[1]) << "," << at(lo[0]) << R"(],"spacing_xyz":[16,16,16]},)"
        << R"("winding_manifest":"winding_tiles.json"})";
    return observe(read_recipe(read_json(dir/(name+".json")), dir));
}

void import_cases(const Path& root) {
    // Node lattice of every window: 48 x 40 x 40 nodes of 16 micrometres.
    const Shape all{48, 40, 40}, lo{9, 7, 5}, part{20, 18, 22};
    const auto whole = observe_box(root, {0, 0, 0}, all, "whole");
    const auto box = observe_box(root, lo, part, "box");
    Index active = 0, outward = 0;
    for (Index z = 0; z < part[0]; ++z)
        for (Index y = 0; y < part[1]; ++y)
            for (Index x = 0; x < part[2]; ++x) {
                const auto i = (z*part[1]+y)*part[2]+x;
                const auto j = ((z+lo[0])*all[1]+y+lo[1])*all[2]+x+lo[2];
                check(box.mask.data[i] == whole.mask.data[j], "cropped mask differs");
                check(std::abs(box.weights.data[i]-whole.weights.data[j]) <= 1e-12*(1+whole.weights.data[j]),
                      "cropped weight differs");
                // Both grids blend the same tiles; only the summation order may differ.
                for (int d = 0; d < 3; ++d)
                    check(std::abs(box.target.data[3*i+d]-whole.target.data[3*j+d]) <=
                              1e-6*(1+std::abs(whole.target.data[3*j+d])),
                          "cropped target differs: " + std::to_string(box.target.data[3*i+d]) + " vs " +
                              std::to_string(whole.target.data[3*j+d]));
            }
    for (Index z = 0; z < all[0]; ++z)
        for (Index y = 0; y < all[1]; ++y)
            for (Index x = 0; x < all[2]; ++x) {
                const auto i = (z*all[1]+y)*all[2]+x;
                if (!whole.mask.data[i]) continue;
                const double rx = double(x)*2-39.5, ry = double(y)*2-39.5;
                const double dot = whole.target.data[3*i]*rx + whole.target.data[3*i+1]*ry;
                if (std::hypot(rx, ry) < 4) continue;
                ++active;
                outward += dot > 0;
            }
    check(active > 1000 && outward == active, "the global signs do not point the field outward");

    // A sign list that does not match the tiles is refused.
    const auto dir = root/"plan"/"winding-surface";
    const auto saved = read_json(dir/"winding_tiles.json").dump();
    auto text = saved;
    const auto at = text.find("\"tile_signs\":[");
    check(at != std::string::npos, "manifest text");
    text.insert(at+14, "1,");
    std::ofstream(dir/"winding_tiles.json", std::ios::trunc) << text;
    reject([&] { observe_box(root, lo, part, "bad"); }, "sign count");
    std::ofstream(dir/"winding_tiles.json", std::ios::trunc) << saved << '\n';
}

void resource_cases(const Path& root) {
    host::Lookahead ahead(5);
    ahead.sample(1);
    check(ahead.depth==1,"shrink immediately");
    ahead.sample(8);
    check(ahead.depth==1,"transient recovery");
    ahead.sample(8);
    check(ahead.depth==2 && ahead.peak==5 && ahead.changes==2,"bounded recovery");
    host::Inventory inventory{"ok",{}};
    reject([&]{host::automatic(inventory);},"missing GPU");
    inventory.devices.resize(8,{10,3,1024});
    check(host::automatic(inventory)=="cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6,cuda:7",
          "CUDA ordinal list");
    check(parse_json(host::describe({4,1024},inventory)).at("devices").array().size()==8,
          "resource inventory");
    inventory.devices[0].major=7;
    reject([&]{host::automatic(inventory);},"mixed profiles");
    check(host::automatic(inventory,true).ends_with("cuda:7"), "mixed inference profiles");
    inventory.devices.resize(1);
    check(host::automatic(inventory)=="cuda:0","single device");
    const auto dir = root/"limits";
    fs::create_directory(dir);
    std::ofstream(dir/"cpu.max") << "150000 100000";
    std::ofstream(dir/"memory.max") << "1024";
    std::ofstream(dir/"memory.high") << "768";
    std::ofstream(dir/"memory.current") << "256";
    host::Budget budget{64,2048};
    budget.limit(dir);
    check(budget.threads==1 && budget.available==512, "nested resource ceilings");
    check(budget.depth(16,8)==4 && budget.depth(16,1)==3, "bounded lookahead");
    std::ofstream(dir/"memory.current") << "4096";
    budget.limit(dir);
    check(budget.available==0 && budget.depth(16,8)==1, "pressure underflow");
    fs::remove_all(dir);

    stream::ReadPool<int> pool(4);
    std::promise<void> release;
    auto gate = release.get_future().share();
    std::vector<std::future<int>> jobs;
    for (int i=0;i<3;++i)
        jobs.push_back(pool.submit([gate,i]{gate.wait(); return i;}));
    auto last = pool.submit([]{return 3;});
    const auto state = last.wait_for(std::chrono::seconds(5));
    release.set_value();
    check(state==std::future_status::ready && last.get()==3,"read across batches");
    for (Index i=0;i<jobs.size();++i) check(jobs[i].get()==int(i),"read order");
    auto bad = pool.submit([]() -> int {throw std::runtime_error("bad CT");});
    reject([&]{bad.get();},"read failure");
    check(pool.submit([]{return 5;}).get()==5,"pool recovery");
}

void voxel_offset_ids_case(const Path& root, const Path& self) {
    const Path sub = root / "voxel-ids";
    fs::create_directories(sub / "plan" / "winding-surface");
    write_ct(sub);
    const auto zs = starts(Z), ys = starts(Y), xs = starts(X);
    std::string windows;
    for (Index a = 0; a < zs.size(); ++a)
        for (Index b = 0; b < ys.size(); ++b)
            for (Index c = 0; c < xs.size(); ++c) {
                char id[64];
                std::snprintf(id, sizeof id, "w%05zu_%05zu_%05zu", zs[a], ys[b], xs[c]);
                if (!windows.empty()) windows += ",";
                windows += std::string(R"({"id":")") + id + R"(","lo_zyx":[)" + std::to_string(zs[a]) +
                           "," + std::to_string(ys[b]) + "," + std::to_string(xs[c]) +
                           R"(],"shape_zyx":[32,32,32]})";
            }
    std::ofstream(sub / "plan" / "winding-surface" / "PLAN.json")
        << R"({"schema":"winding-surface-scroll-v1","recipe":"atlas-winding-scroll-reduced-v1",)"
        << R"("ratio":2,"window":32,"overlap":8,"batch":3,"compile":false,"invalid_value":0,)"
        << R"("air_max":null,"model_path":null,"voxel_spacing_um":8.0,"origin_xyz":[0,0,0],)"
        << R"("frame":"synthetic","windows":[)" << windows << "]}";
    const std::string config = R"({"schema":"sprezzatura-winding-v1","ct":"ct.npy","readers":2,"batch":4})";
    const auto res = run(sub, self, "flip,flip", config);
    check(res.at("status").str() == "READY", "voxel-ids run not ready");
    const auto folder = sub / "plan" / "winding-surface";
    const auto manifest = read_json(folder / "winding_tiles.json");
    const auto& sync = manifest.at("sync");
    check(sync.at("overlap_edges").size_value() > 0, "voxel-ids overlap_edges must be positive");
    check(sync.at("frustrated_edges").size_value() == 0, "voxel-ids frustrated_edges must be zero");
    const auto& tiles = manifest.at("tiles").array();
    const auto& signs = manifest.at("tile_signs").array();
    const Index total = zs.size() * ys.size() * xs.size();
    const Index air = ys.size() * xs.size();
    check(tiles.size() == total && signs.size() == total, "voxel-ids tile count");
    Index checked = 0, flipped = 0;
    for (Index i = 0; i < total; ++i) {
        const auto archive = folder / tiles[i].at("path").str();
        const auto prob = load_npz(archive, "surface_prob");
        const auto phase = load_npz(archive, "phase");
        double weighted = 0;
        for (Index k = 0; k < prob.data.size(); ++k) weighted += prob.data[k] * phase.data[k];
        if (weighted == 0) continue;
        const int want = weighted > 0 ? 1 : -1;
        check(int(signs[i].number()) == want, "voxel-ids sign mismatch for " + tiles[i].at("id").str());
        ++checked;
        flipped += want < 0;
    }
    check(checked == total - air, "voxel-ids checked count");
    check(flipped > 0 && flipped < checked, "voxel-ids flipped tile count");
}

void sparse_air_case(const Path& root, const Path& self) {
    const Path sub = root / "sparse-air";
    fs::create_directories(sub / "plan" / "winding-surface");
    write_ct(sub);
    const auto zs = starts(Z), ys = starts(Y), xs = starts(X);
    std::string windows;
    for (Index a = 0; a < zs.size(); ++a)
        for (Index b = 0; b < ys.size(); ++b)
            for (Index c = 0; c < xs.size(); ++c) {
                char id[64];
                std::snprintf(id, sizeof id, "w%04zu_%04zu_%04zu", a, b, c);
                if (!windows.empty()) windows += ",";
                windows += std::string(R"({"id":")") + id + R"(","lo_zyx":[)" + std::to_string(zs[a]) +
                           "," + std::to_string(ys[b]) + "," + std::to_string(xs[c]) +
                           R"(],"shape_zyx":[32,32,32]})";
            }
    std::ofstream(sub / "plan" / "winding-surface" / "PLAN.json")
        << R"({"schema":"winding-surface-scroll-v1","recipe":"atlas-winding-scroll-reduced-v1",)"
        << R"("ratio":2,"window":32,"overlap":8,"batch":3,"compile":false,"invalid_value":0,)"
        << R"("air_max":0,"model_path":null,"voxel_spacing_um":8.0,"origin_xyz":[0,0,0],)"
        << R"("frame":"synthetic","windows":[)" << windows << "]}";
    const std::string config = R"({"schema":"sprezzatura-winding-v1","ct":"ct.npy","readers":2,"batch":4,"sparse_air":true,"robust_sync":true})";
    const auto res = run(sub, self, "flip,flip", config);
    check(res.at("status").str() == "READY", "sparse-air run not ready");
    const auto folder = sub / "plan" / "winding-surface";
    const auto manifest = read_json(folder / "winding_tiles.json");
    const auto& sync = manifest.at("sync");
    check(sync.at("overlap_edges").size_value() > 0, "sparse-air overlap_edges must be positive");
    check(sync.at("frustrated_edges").size_value() == 0, "sparse-air frustrated_edges must be zero");
    check(sync.at("embedding_channels").size_value() == 2, "sparse-air embedding channels must come from live tiles");
    const auto& tiles = manifest.at("tiles").array();
    const Index air_expected = ys.size() * xs.size();
    Index air_seen = 0;
    for (const auto& t : tiles) {
        const auto id = t.at("id").str();
        const auto arch = folder / t.at("path").str();
        if (t.has("air") && t.at("air").boolean()) {
            check(t.at("sha256").str().empty(), "sparse-air sha256 must be empty for " + id);
            check(!fs::exists(arch), "sparse-air must not write npz for " + id);
            ++air_seen;
        } else {
            check(fs::is_regular_file(arch), "sparse-air missing npz for live tile " + id);
        }
    }
    check(air_seen == air_expected, "sparse-air tile count mismatch");
    // Reopening a sealed sparse_air manifest must succeed without reading missing air NPZs.
    std::ofstream(sub / "deny-start") << "1";
    const auto reopen = run(sub, self, "flip,flip", config);
    check(reopen.at("status").str() == "READY" && reopen.at("windows_inferred").size_value() == 0,
          "sparse-air sealed reopen failed");
    fs::remove(sub / "deny-start");

    // Verify exact parity of robust_sync sign synchronisation between sparse_air=true and sparse_air=false.
    const Path sub_dense = root / "sparse-air-dense-ref";
    fs::create_directories(sub_dense / "plan" / "winding-surface");
    write_ct(sub_dense);
    fs::copy_file(folder / "PLAN.json", sub_dense / "plan" / "winding-surface" / "PLAN.json");
    const std::string dense_config = R"({"schema":"sprezzatura-winding-v1","ct":"ct.npy","readers":2,"batch":4,"sparse_air":false,"robust_sync":true})";
    const auto dense_res = run(sub_dense, self, "flip,flip", dense_config);
    check(dense_res.at("status").str() == "READY", "dense robust_sync ref run not ready");
    const auto dense_manifest = read_json(sub_dense / "plan" / "winding-surface" / "winding_tiles.json");
    const auto& dense_sync = dense_manifest.at("sync");
    check(sync.at("overlap_edges").size_value() == dense_sync.at("overlap_edges").size_value(),
          "sparse-air overlap_edges parity mismatch");
    check(sync.at("frustrated_edges").size_value() == dense_sync.at("frustrated_edges").size_value(),
          "sparse-air frustrated_edges parity mismatch");
    check(std::abs(sync.at("outward").at("flux_xy").number() -
                   dense_sync.at("outward").at("flux_xy").number()) == 0.0,
          "sparse-air outward.flux_xy parity mismatch");
    const auto& sparse_signs = manifest.at("tile_signs").array();
    const auto& dense_signs = dense_manifest.at("tile_signs").array();
    check(sparse_signs.size() == dense_signs.size(), "sparse-air sign count parity mismatch");
    for (Index i = 0; i < sparse_signs.size(); ++i)
        check(sparse_signs[i].number() == dense_signs[i].number(), "sparse-air tile_sign parity mismatch");
}

void cases(const Path& root, const Path& self) {
    voxel_offset_ids_case(root, self);
    sparse_air_case(root, self);
    write_ct(root);
    write_plan(root);
    // Batch four crosses the boundary at window 27 between live CT and pure air.
    const std::string config = R"({"schema":"sprezzatura-winding-v1","ct":"ct.npy","readers":2,"batch":4})";
    reject([&] { run(root, self, "cpu", R"({"schema":"other","ct":"ct.npy"})"); }, "schema");
    reject([&] { run(root, self, "cpu", R"({"schema":"sprezzatura-winding-v1","ct":"ct.npy","x":1})"); },
           "unknown key");
    reject([&] { run(root, Path("relative"), "cpu", config); }, "relative provider");
    reject([&] { run(root, self, "fail", config); }, "worker failure");
    std::ofstream(root/"precision.json") << "{}";
    RunOptions profiled;
    profiled.output = root/"plan";
    profiled.binary_sha256 = std::string(64, '1');
    for (const auto device : {"missing-profile", "wrong-profile", "wrong-engine"})
        reject([&] { winding_stream(root/"winding.json", self, root/"weights.pt", device, profiled,
                                    root/"precision.json"); }, "inconsistent provider identity");

    const auto folder = root/"plan"/"winding-surface";
    const Index total = starts(Z).size()*starts(Y).size()*starts(X).size();
    const auto retry = [&] { return run(root, self, "retry", config); };
    const auto mode = root/"output-mode";
    for (const auto bad : {"nan", "scalar"}) {
        std::ofstream(mode) << bad;
        reject(retry, bad);
        check(!fs::exists(folder/"winding_tiles.json"), "malformed embedding published");
        fs::remove(mode);
        const auto repaired = retry();
        check(repaired.at("windows_inferred").size_value() == 1 &&
              repaired.at("windows_kept").size_value() == total-1, "bad reply was not repaired selectively");
        fs::remove(folder/"winding_tiles.json");
        fs::remove(folder/"tiles"/"w0000_0000_0000.json");
    }
    const auto cpu = [&] { return run(root, self, "cpu", config); };
    for (const auto mixed : {"mixed", "width"}) {
        std::ofstream(mode) << mixed;
        reject(cpu, mixed);
        check(!fs::exists(folder/"winding_tiles.json"), "mixed embedding layouts published");
    }
    std::ofstream(mode) << "surface";
    const auto surface = cpu();
    check(surface.at("status").str() == "READY" &&
          surface.at("sync").at("embedding_channels").size_value() == 0 &&
          surface.at("windows_inferred").size_value() == total, "surface-only grid");
    check(cpu().at("windows_inferred").size_value() == 0, "surface-only reuse");
    fs::remove(mode);
    fs::remove(folder/"winding_tiles.json");

    const auto first = run(root, self, "flip,flip", config);
    check(first.at("status").str() == "READY", "first run not ready");
    check(first.at("sync").at("embedding_channels").size_value() == 2, "embedding width");
    check(first.at("windows").size_value() == total, "window count");
    // Windows starting at z 64 hold only the invalid value.
    const Index air = starts(Y).size()*starts(X).size();
    check(first.at("air_windows").size_value() == air, "air windows");

    const auto manifest = read_json(folder/"winding_tiles.json");
    check(manifest.at("schema").str() == "winding-tiles-v1", "manifest schema");
    check(manifest.at("frame").str() == "synthetic", "manifest frame");
    check(manifest.at("voxel_um").number() == 16., "manifest node spacing");
    const auto& tiles = manifest.at("tiles").array();
    const auto& signs = manifest.at("tile_signs").array();
    check(tiles.size() == total && signs.size() == total, "manifest tiles");
    check(manifest.at("sync").at("frustrated_edges").size_value() == 0, "frustrated edges");
    check(manifest.at("sync").at("outward").at("applied").boolean(), "outward not applied");
    std::map<std::string,int> expected;
    for (Index i = 0; i < total; ++i) {
        const auto& tile = tiles[i];
        const auto id = tile.at("id").str();
        const auto archive = folder/tile.at("path").str();
        check(file_hash(archive) == tile.at("sha256").str(), "tile hash");
        const auto record = read_json(folder/"tiles"/(id+".json"));
        check(record.at("sha256").str() == tile.at("sha256").str(), "record hash");
        check(record.at("device").str() == "flip", "wrong worker device");
        const auto prob = load_npz(archive, "surface_prob");
        check(prob.shape == std::vector<Index>{16, 16, 16}, "tile node shape");
        const auto phase = load_npz(archive, "phase");
        double weighted = 0;
        for (Index k = 0; k < prob.data.size(); ++k) weighted += prob.data[k]*phase.data[k];
        if (weighted == 0) continue; // air
        // The radial phase rises outward, so a turned-over window needs sign -1.
        const int want = weighted > 0 ? 1 : -1;
        expected[id] = want;
        check(int(signs[i].number()) == want, "sign of " + id);
    }
    check(expected.size() == total-air, "every surface window was checked");
    Index flipped = 0;
    for (const auto& [id, sign] : expected) flipped += sign < 0;
    check(flipped > 0 && flipped < expected.size(), "the stand-in turned some windows over");

    import_cases(root);

    const auto published = folder/"winding_tiles.json";
    const auto receipt = folder/"winding_receipt.json";
    const auto reopen = [&] { return run(root, self, "flip,flip", config); };
    const auto digest = file_hash(published);
    // A matching grid must reopen without starting a model worker.
    std::ofstream(root/"deny-start") << "1";
    check(reopen().at("status").str() == "READY", "published rerun");
    fs::remove(root/"deny-start");
    check(!::setenv("WF_TEST_WINDING_PRECISION", "bf16", 1), "set test precision");
    reject(reopen, "changed compiled provider precision");
    check(!::unsetenv("WF_TEST_WINDING_PRECISION"), "unset test precision");

    // Published results are immutable, including the signs and their audit.
    std::ofstream(published) << "invalid";
    reject(reopen, "corrupt manifest");
    auto flipped_grid = manifest.object();
    auto changed_signs = signs;
    changed_signs.front() = Json(Json::Number{signs.front().number() > 0 ? "-1" : "1"});
    flipped_grid["tile_signs"] = Json(changed_signs);
    std::ofstream(published) << Json(flipped_grid).dump() << '\n';
    reject(reopen, "changed valid sign");
    std::ofstream(published) << manifest.dump() << '\n';
    const auto proof = read_json(receipt);
    std::ofstream(receipt) << "{}";
    reject(reopen, "broken receipt");
    std::ofstream(receipt) << proof.dump() << '\n';
    write_ct(root, true);
    reject(reopen, "changed CT");
    write_ct(root);
    std::ofstream(root/"weights.pt") << "other";
    reject(reopen, "changed weights");
    std::ofstream(root/"weights.pt") << "synthetic";
    reject([&] { run(root, self, "cpu", config); }, "changed device");
    const auto compiled = R"({"schema":"sprezzatura-winding-v1","ct":"ct.npy","batch":4,"engine":"compile"})";
    reject([&] { run(root, self, "flip", compiled); }, "changed inference engine");
    std::ofstream(folder/"PLAN.json", std::ios::app) << " ";
    reject(reopen, "changed plan");
    write_plan(root);
    const auto other = root/"other-provider";
    fs::copy_file(self, other);
    std::ofstream(other, std::ios::app) << "other";
    reject([&] { run(root, other, "flip", config); }, "changed provider");
    RunOptions alternate;
    alternate.output = root/"plan";
    alternate.binary_sha256 = std::string(64, '2');
    reject([&] { winding_stream(root/"winding.json", self, root/"weights.pt", "flip", alternate); },
           "changed host");
    check(file_hash(published) == digest && reopen().at("status").str() == "READY",
          "refusal modified a published grid");

    // Resume: only the missing window is inferred; the signs are the same.
    const auto victim = tiles[5].at("id").str();
    fs::remove(folder/"winding_tiles.json");
    fs::remove(folder/"tiles"/(victim+".npz"));
    const auto resumed = run(root, self, "flip", config);
    check(resumed.at("windows_inferred").size_value() == 1, "resume inferred more than the gap");
    check(resumed.at("windows_kept").size_value() == total-1, "resume kept count");
    const auto again = read_json(folder/"winding_tiles.json").at("tile_signs").array();
    for (Index i = 0; i < total; ++i)
        check(again[i].number() == signs[i].number(), "resumed signs differ");

    // A changed record is not trusted: the window is inferred again.
    fs::remove(folder/"winding_tiles.json");
    std::ofstream(folder/"tiles"/(victim+".json")) << R"({"sha256":"0","lo_zyx":[0,0,0],"shape_zyx":[32,32,32]})";
    check(run(root, self, "flip", config).at("windows_inferred").size_value() == 1, "stale record kept");

    // A published tile with changed bytes fails. A partial grid repairs that tile.
    std::ofstream(folder/"tiles"/(victim+".npz"), std::ios::app) << "damage";
    reject(reopen, "damaged published tile");
    fs::remove(published);
    check(reopen().at("windows_inferred").size_value() == 1, "damaged partial tile retained");

    // An incomplete grid reuses only windows of the current model and CT.
    fs::remove(published);
    write_ct(root, true);
    const auto updated = reopen();
    check(updated.at("windows_inferred").size_value() == 1 &&
          updated.at("windows_kept").size_value() == total-1, "CT window identity");
    check(read_json(published).at("tiles").array().front().at("sha256").str() !=
          tiles.front().at("sha256").str(), "changed CT did not reach the archive");
    fs::remove(published);
    std::ofstream(root/"weights.pt") << "other";
    check(reopen().at("windows_inferred").size_value() == total, "old model reused");
    check(read_json(published).at("checkpoint_sha256").str() == file_hash(root/"weights.pt"),
          "wrong model in manifest");

    // A script can bind the runtime behind its launcher without changing
    // the window wire protocol. A changed runtime invalidates the whole grid.
    const auto script = root/"provider";
    fs::create_symlink(self, root/"provider.native");
    const auto wrapper = [&](bool declared) {
        std::ofstream out(script);
        out << "#!/bin/sh\n";
        if (declared) out << "# sprezzatura-winding-identity-v1\n";
        out << "exec \"$0.native\" \"$@\"\n";
        out.close();
        fs::permissions(script, fs::perms::owner_all);
    };
    wrapper(true);
    const auto scripted = [&] { return run(root, script, "flip", config); };
    fs::remove(published);
    check(scripted().at("windows_inferred").size_value() == total &&
          scripted().at("windows_inferred").size_value() == 0, "script identity reuse");
    std::ofstream(root/"runtime-changed") << "1";
    reject(scripted, "changed script package");
    fs::remove(published);
    check(scripted().at("windows_inferred").size_value() == total, "changed package reused");
    wrapper(false);
    fs::remove(published);
    check(!scripted().at("reusable").boolean(), "unidentified script declared reusable");
    reject(scripted, "unidentified script reuse");

    // Repackage the same grid without changing global sign synchronisation.
    fs::remove(published);
    write_plan(root);
    auto plan=read_json(folder/"PLAN.json").object();
    const auto windows=plan.extract("windows").mapped().dump();
    const auto page=folder/"windows-0.json";
    std::ofstream(page)<<windows;
    plan["schema"]=Json(std::string("winding-surface-scroll-paged-v1"));
    plan["pages"]=Json(Json::List{Json(file_hash(page))});
    plan["count"]=Json(Json::Number{std::to_string(total)});
    std::ofstream(folder/"PLAN.json")<<Json(std::move(plan)).dump();
    const auto paged=[&]{return run(root,self,"flip",config);};
    check(paged().at("windows_inferred").size_value()==total,"paged inference");
    check(paged().at("windows_kept").size_value()==total,"paged resume");
    const auto signed_page=folder/"signed-tiles-0.json";
    const auto entries=read_json(signed_page);
    check(entries.array().size()==total,"signed page length");
    const auto original=observe_box(root,{0,0,0},{48,40,40},"paged");
    check(!original.target.data.empty(),"paged import");
    RunOptions prepare;
    prepare.binary_sha256=std::string(64,'1');
    prepare.output=root/"paged-prepare";
    const auto prepare_grid=[&]{return scroll_prepare(folder/"paged.json",prepare);};
    const auto grid_receipt=prepare_grid();
    check(parse_json(grid_receipt).at("status").str()=="COMPLETE" && grid_receipt==prepare_grid(),
          "paged field preparation seal");
    const auto solve=read_json(prepare.output/"complete/solve.json");
    const auto match=[&](const char* key,const Array& expected) {
        const auto& product=solve.at("observations").at(key);
        const auto path=prepare.output/"complete"/product.at("path").str();
        const auto values=load_array(path);
        check(file_hash(path)==product.at("sha256").str() && values.shape==expected.shape &&
              values.data==expected.data,"paged field product mismatch");
    };
    match("target",original.target);
    match("weights",original.weights);
    match("observed",original.mask);
    std::ofstream(signed_page,std::ios::app)<<" ";
    reject(paged,"changed published page");
    reject([&]{observe_box(root,{0,0,0},{48,40,40},"damaged");},"page checksum");
    std::ofstream(page,std::ios::app)<<" ";
    reject(paged,"changed input page");

    // Legacy input with whitespace inside the array exceeds the ordinary
    // decoder limit. It must publish and reopen using signed pages.
    fs::remove(published);
    write_plan(root);
    const auto large_path=folder/"PLAN.json";
    auto large=read_json(large_path).dump();
    const auto start=large.find("\"windows\":[");
    check(start!=std::string::npos,"legacy window list");
    large.insert(start+11,16U<<20,' ');
    std::ofstream(large_path)<<large;
    reject([&]{read_json(large_path);},"global JSON bound");
    check(paged().at("windows_inferred").size_value()==total &&
          paged().at("windows_kept").size_value()==total,"large plan recovery");
    const auto reread=observe_box(root,{0,0,0},{48,40,40},"large");
    check(original.target.data==reread.target.data && original.mask.data==reread.mask.data &&
          original.weights.data==reread.weights.data,"large plan product mismatch");

    // A window outside the CT is refused.
    fs::remove(folder/"winding_tiles.json");
    write_plan(root);
    {
        auto text = read_json(folder/"PLAN.json").dump();
        const auto at = text.find("\"lo_zyx\":[0,0,0]");
        check(at != std::string::npos, "plan text");
        text.replace(at, 16, "\"lo_zyx\":[90,0,0]");
        std::ofstream(folder/"PLAN.json", std::ios::trunc) << text;
    }
    reject([&] { run(root, self, "flip", config); }, "window outside the CT");
}

} // namespace

int main(int argc, char** argv) try {
    if (argc == 4 && std::string(argv[1]) == "--winding-identity") {
        const bool changed = fs::exists(Path(argv[0]).parent_path()/"runtime-changed");
        const auto precision = std::getenv("WF_TEST_WINDING_PRECISION") ? "bf16" : "float";
        const std::string mode = argv[3];
        Json::Object device{{"precision", Json(std::string(precision))},
                            {"engine", Json(std::string("native"))},
                            {"requested_engine", Json(std::string(mode == "wrong-engine" ? "compile" : argv[2]))},
                            {"profile_sha256", Json(std::string(64, 'd'))}};
        if (const auto* profile = std::getenv("SPREZZATURA_NN_PRECISION_PROFILE"); profile && *profile) {
            const auto sha = file_hash(profile);
            device["profile_sha256"] = Json(sha);
            if (mode != "missing-profile")
                device["precision_profile_sha256"] = Json(mode == "wrong-profile" ? std::string(64, '0') : sha);
        }
        const auto info = Json(Json::Object{
            {"schema", Json(std::string("sprezzatura-winding-identity-v1"))},
            {"implementation_sha256", Json(std::string(64, changed ? 'a' : 'b'))},
            {"devices", Json(Json::Object{{argv[3], Json(std::move(device))}})}}).dump();
        std::string reply;
        put(reply, info.size(), 4);
        reply += info;
        return write_all(reply.data(), reply.size()) ? 0 : 1;
    }
    if (argc == 11 && std::string(argv[1]) == "winding-surface" &&
        Path(argv[0]).filename() == "provider.native") return provider(argv);
    if (argc == 12 && std::string(argv[1]) == "winding-surface" && std::string(argv[5]) == "--stream") {
        const auto* profile = std::getenv("SPREZZATURA_NN_PRECISION_PROFILE");
        if (std::string(argv[11]) != (profile && *profile ? file_hash(profile) : std::string(64, 'd'))) return 1;
        return provider(argv);
    }
    check(argc == 1, "unknown test arguments");
    Scratch root;
    resource_cases(root.dir);
    cases(root.dir, fs::canonical(argv[0]));
    return 0;
} catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
