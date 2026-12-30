#include "winding_pages.hpp"
#include "wf/winding_stream.hpp"
#include "wf/arrays.hpp"
#include "wf/events.hpp"
#include "wf/json.hpp"
#include "wf/volume_source.hpp"
#include "arrays_detail.hpp"
#include "prepare_detail.hpp"
#include "stream_worker.hpp"
#include "host_budget.hpp"
#include "read_pool.hpp"
#include "system_error.hpp"
#include "transactions.hpp"

#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <poll.h>
#include <set>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

extern char** environ;

namespace wf::flow {
namespace {
namespace fs = std::filesystem;
using U8 = unsigned char;
using Index = std::size_t;
using Dims = std::array<Index,3>; // ZYX
using arrays::require;
using Clock = std::chrono::steady_clock;

constexpr const char* plan_schema = "winding-surface-scroll-v1";
constexpr const char* recipe_name = "atlas-winding-scroll-reduced-v1";

double seconds(Clock::time_point from) {
    return std::chrono::duration<double>(Clock::now()-from).count();
}

std::string hex(const unsigned char* bytes, unsigned length) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string out(2*length, '0');
    for (unsigned i = 0; i < length; ++i) {
        out[2*i] = digits[bytes[i] >> 4];
        out[2*i+1] = digits[bytes[i] & 15];
    }
    return out;
}

std::string sha256(const U8* data, Index size) {
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned length = 0;
    require(EVP_Digest(data, size, digest, &length, EVP_sha256(), nullptr) == 1 && length == 32,
            "cannot compute SHA-256");
    return hex(digest, length);
}

std::string digest(const std::string& value) {
    return sha256(reinterpret_cast<const U8*>(value.data()), value.size());
}

Json whole(std::uint64_t n) { return Json(Json::Number{std::to_string(n)}); }

Json real(double v) {
    char text[64];
    const auto end = std::to_chars(text, text+sizeof text, v);
    return Json(Json::Number{std::string(text, std::size_t(end.ptr-text))});
}

Json triple(const Dims& d) { return Json(Json::List{whole(d[0]), whole(d[1]), whole(d[2])}); }

Dims dims(const Json& j) {
    const auto& a = j.array();
    require(a.size() == 3, "expected three ZYX values");
    return {a[0].size_value(), a[1].size_value(), a[2].size_value()};
}

// The record commits an archive. The manifest commits the entire signed grid.
// Hold the directory lease throughout, including the last rename.
void write_atomic(const Path& path, const void* data, Index size, bool do_sync = true) {
    const auto partial = path.parent_path()/("."+path.filename().string()+".partial");
    fs::remove(partial);
    std::ofstream file(partial, std::ios::binary|std::ios::trunc);
    file.exceptions(std::ios::failbit|std::ios::badbit);
    file.write(static_cast<const char*>(data), std::streamsize(size));
    file.close();
    if (do_sync) transaction::sync_path(partial);
    fs::rename(partial, path);
    if (do_sync) transaction::sync_path(path.parent_path());
}

void write_text(const Path& path, const std::string& text, bool do_sync = true) {
    write_atomic(path, text.data(), text.size(), do_sync);
}

struct Window {
    std::string id;
    Dims lo{}, shape{}, key{};
};

struct Settings {
    VolumeSource ct_source;
    Index batch = 2, readers = 4, writers = 2;
    std::string engine = "eager";
    bool robust_sync = false;  // Robust tile sign synchronisation.
    bool fast_fsync = false;   // Opt-in: defer fsync until manifest publication.
    bool sparse_air = false;   // Opt-in: skip worker IPC for air windows (writes manifest air flag).
    Index ratio = 1;
    double voxel = 1;               // CT micrometres
    std::array<double,3> origin{};  // XYZ micrometres
    std::optional<int> invalid;
    std::optional<double> air_max;
    std::string frame;
    bool paged = false;
    std::vector<Window> windows;
};

Settings parse(const Path& file, const Path& root) {
    const auto j = read_json(file);
    for (const auto& [key, value] : j.object()) {
        (void)value;
        static constexpr std::string_view known[]{"schema","ct","batch","readers","writers","engine",
            "robust_sync","fast_fsync","sparse_air","cache_dir","online","max_cache_bytes"};
        require(std::find(std::begin(known), std::end(known), key) != std::end(known),
                "unknown winding stream key: " + key);
    }
    require(j.at("schema").str() == "sprezzatura-winding-v1", "invalid winding stream schema");
    Settings s;
    const auto base_dir = fs::absolute(file).parent_path();
    const auto vol_defaults = parse_volume_defaults(j, base_dir);
    s.ct_source = VolumeSource::open_required(j, "ct", base_dir, vol_defaults, {.pin_local = false});

    std::set<Dims> unique;
    const auto append = [&](const Json& w) {
        Window window{w.at("id").str(), dims(w.at("lo_zyx")), dims(w.at("shape_zyx")), {}};
        // Window ids name their grid key: wZZZZ_YYYY_XXXX.
        const auto& id = window.id;
        require(id.size() >= 2 && id[0] == 'w', "invalid window id");
        Index at = 1;
        for (int d = 0; d < 3; ++d) {
            const auto end = d < 2 ? id.find('_', at) : id.size();
            require(end != std::string::npos, "invalid window id");
            const auto r = std::from_chars(id.data()+at, id.data()+end, window.key[d]);
            require(r.ec == std::errc{} && r.ptr == id.data()+end, "invalid window id");
            at = end+1;
        }
        require(unique.insert(window.key).second, "duplicate winding window key");
        s.windows.push_back(std::move(window));
    };
    const auto path=root/"winding-surface"/"PLAN.json";
    const bool large=fs::file_size(path)>(16U<<20);
    const auto plan=large ? winding_pages::legacy(path,append) : read_json(path);
    s.paged = plan.at("schema").str()=="winding-surface-scroll-paged-v1";
    require(!large || !s.paged,"oversized winding index");
    require(s.paged || plan.at("schema").str() == plan_schema, "not a scroll winding-surface plan");
    require(plan.at("recipe").str() == recipe_name, "unsupported winding-surface recipe");
    s.ratio = plan.at("ratio").size_value();
    require(s.ratio >= 1 && s.ratio <= 64, "winding ratio out of range");
    s.voxel = plan.at("voxel_spacing_um").number();
    require(std::isfinite(s.voxel) && s.voxel > 0, "invalid CT spacing");
    const auto& origin = plan.at("origin_xyz").array();
    require(origin.size() == 3, "expected an XYZ origin");
    for (int d = 0; d < 3; ++d) s.origin[d] = origin[d].number();
    s.frame = plan.at("frame").str();
    if (plan.has("invalid_value") && !plan.at("invalid_value").is_null()) {
        const double v = plan.at("invalid_value").number();
        require(v >= 0 && v <= 255 && v == std::floor(v), "invalid value must be a uint8 sample");
        s.invalid = int(v);
    }
    if (plan.has("air_max") && !plan.at("air_max").is_null()) s.air_max = plan.at("air_max").number();
    s.batch = plan.at("batch").size_value();
    if (plan.has("compile") && plan.at("compile").boolean()) s.engine = "compile";
    if (s.paged) {
        require(!plan.has("windows"),"ambiguous paged winding plan");
        winding_pages::visit(plan,root/"winding-surface",true,
            [&](const Path&,const std::string&,const Json::List& page) {
                for (const auto& w:page) append(w);
            });
    } else if (!large) {
        for (const auto& w:plan.at("windows").array()) append(w);
    }
    for (const auto& window:s.windows) {
        for (int d = 0; d < 3; ++d) {
            const auto phase = s.windows[0].lo[d]%s.ratio;
            require(window.shape[d] >= 2*s.ratio && window.shape[d] <= 1024 &&
                    window.lo[d]%s.ratio == phase, "windows must share the field lattice");
        }
    }
    s.paged = s.paged || large || s.windows.size()>16384;
    require(!s.windows.empty(), "the plan has no winding window");

    const auto count = [&](const char* key, Index fallback, Index low, Index high) {
        const auto n = j.has(key) ? j.at(key).size_value() : fallback;
        require(n >= low && n <= high, std::string("winding stream value out of range: ") + key);
        return n;
    };
    s.batch = count("batch", s.batch, 1, 64);
    const auto cpu = host::inspect().threads;
    s.readers = count("readers", std::clamp<Index>(cpu/2, 1, 64), 1, 64);
    s.writers = count("writers", std::clamp<Index>(cpu/4, 1, 16), 1, 16);
    if (j.has("engine")) s.engine = j.at("engine").str();
    require(s.engine == "eager" || s.engine == "compile", "engine must be eager or compile");
    if (j.has("robust_sync")) s.robust_sync = j.at("robust_sync").boolean();
    if (j.has("fast_fsync")) s.fast_fsync = j.at("fast_fsync").boolean();
    if (j.has("sparse_air")) s.sparse_air = j.at("sparse_air").boolean();
    return s;
}

template<class T> using Channel = stream::Channel<T>;

// One worker per device loads the weights once and reduces whole batches.
class Worker : public stream::Worker {
    static std::vector<std::string> command(const Path& executable, const Path& checkpoint,
                                            const std::string& device, const Path& stage,
                                            const Settings& s, const Json& implementation) {
        char spacing[64];
        const auto end = std::to_chars(spacing, spacing+sizeof spacing, s.voxel);
        std::vector<std::string> args{executable.string(), "winding-surface", device, checkpoint.string(),
                stage.string(), "--stream", std::to_string(s.ratio),
                std::string(spacing, std::size_t(end.ptr-spacing)),
                s.invalid ? std::to_string(*s.invalid) : "none", std::to_string(s.batch), s.engine};
        if (!implementation.is_null()) {
            const auto& profile = implementation.at("devices").at(device);
            if (profile.has("profile_sha256")) args.push_back(profile.at("profile_sha256").str());
        }
        return args;
    }
public:
    Worker(const Path& executable, const Path& checkpoint, const std::string& device,
           const Path& stage, const Settings& s, const Json& implementation,
           std::function<bool()> interrupted, bool tune, const Path& profile,
           const std::string& checkpoint_sha256 = {},
           const std::map<std::string, std::string>& env_overrides = {})
        : stream::Worker(command(executable, checkpoint, device, stage, s, implementation), std::move(interrupted),
                         "winding worker", tune, profile, checkpoint_sha256, env_overrides) {}
    // Sends the windows with their air flags; returns one tile archive per window.
    std::vector<std::vector<U8>> reduce(const std::vector<const Window*>& windows,
                                        const std::vector<std::vector<U8>>& ct,
                                        const std::vector<U8>& air) {
        const auto le32 = [](std::uint32_t v, U8* out) {
            for (int b = 0; b < 4; ++b) out[b] = U8(v >> (8*b));
        };
        request(windows.size());
        for (Index i = 0; i < windows.size(); ++i) {
            U8 shape[16];
            for (int d = 0; d < 3; ++d) le32(std::uint32_t(windows[i]->shape[d]), shape+4*d);
            le32(air[i] ? 1u : 0u, shape+12);
            transmit(shape, 16);
            transmit(ct[i].data(), ct[i].size());
        }
        answered();
        std::vector<std::vector<U8>> out(windows.size());
        for (auto& archive : out) {
            U8 size[8];
            receive(size, 8);
            std::uint64_t length = 0;
            for (int b = 0; b < 8; ++b) length |= std::uint64_t(size[b]) << (8*b);
            fail(length >= 22 && length <= (std::uint64_t{1} << 34), "returned an invalid archive");
            archive.resize(length);
            receive(archive.data(), length);
            fail(archive[0] == 'P' && archive[1] == 'K', "returned an invalid archive");
        }
        return out;
    }
};

bool valid_sha(const std::string& value) {
    return value.size() == 64 && value.find_first_not_of("0123456789abcdef") == std::string::npos;
}

// Old providers can predict but cannot attest their effective precision.
// Probe only providers that advertise the protocol. A script must opt in
// in its header. A compiled worker retains the schema in its data section.
bool advertises_identity(const Path& provider) {
    constexpr std::string_view marker = "sprezzatura-winding-identity-v1";
    std::ifstream file(provider, std::ios::binary);
    std::array<char, 65536> buffer;
    Index keep = 0;
    bool first = true;
    while (file.read(buffer.data()+keep, std::streamsize(buffer.size()-keep)) || file.gcount()) {
        const std::string_view chunk(buffer.data(), keep+Index(file.gcount()));
        if (first && chunk.starts_with("#!"))
            return chunk.substr(0, 512).find("# sprezzatura-winding-identity-v1") != std::string_view::npos;
        first = false;
        if (chunk.find(marker) != std::string_view::npos) return true;
        if (chunk.size() < buffer.size()) break;
        keep = marker.size()-1;
        std::copy_n(chunk.end()-keep, keep, buffer.begin());
    }
    return false;
}

Json runtime(const Path& provider, const std::set<std::string>& devices,
             const std::string& engine, const std::function<bool()>& stop, bool tune,
             const Path& selected, const std::string& checkpoint_sha256 = {}) {
    if (!advertises_identity(provider)) return Json();
    std::vector<std::string> args{provider.string(), "--winding-identity", engine};
    args.insert(args.end(), devices.begin(), devices.end());
    stream::Worker probe(std::move(args), stop, "winding provider identity", tune, selected, checkpoint_sha256);
    U8 head[4];
    probe.receive(head, 4);
    Index size = 0;
    for (int i = 0; i < 4; ++i) size |= Index(head[i]) << (8*i);
    require(size > 0 && size <= 65536, "invalid winding identity length");
    std::string data(size, '\0');
    probe.receive(reinterpret_cast<U8*>(data.data()), size);
    probe.finish();
    const auto info = parse_json(data);
    require(info.at("schema").str() == "sprezzatura-winding-identity-v1" &&
            valid_sha(info.at("implementation_sha256").str()) &&
            info.at("devices").object().size() == devices.size(), "invalid winding provider identity");
    for (const auto& name : devices) {
        const auto& profile = info.at("devices").at(name);
        require(!profile.at("precision").str().empty() && !profile.at("engine").str().empty(),
                "missing winding provider precision or engine");
        require(!profile.has("requested_engine") || profile.at("requested_engine").str() == engine,
                "winding provider reported a different engine request");
        if (profile.has("profile_sha256"))
            require(valid_sha(profile.at("profile_sha256").str()), "invalid winding profile digest");
    }
    return info;
}

std::vector<U8> window_bytes(const VolumeSource& reader, const Window& w) {
    std::vector<U8> bytes(w.shape[0]*w.shape[1]*w.shape[2]);
    reader.bytes(w.lo, {w.lo[0]+w.shape[0], w.lo[1]+w.shape[1], w.lo[2]+w.shape[2]}, bytes.data());
    return bytes;
}

Json window_record(const Window& w, const std::string& identity, const std::string& device,
                   const std::string& ct, const std::string& archive) {
    return Json(Json::Object{{"schema", Json(std::string("sprezzatura-winding-window-v2"))},
        {"id", Json(w.id)}, {"lo_zyx", triple(w.lo)}, {"shape_zyx", triple(w.shape)},
        {"device", Json(device)}, {"run_sha256", Json(identity)},
        {"ct_sha256", Json(ct)}, {"sha256", Json(archive)}});
}

bool retained(const Path& tiles, const Window& w, const VolumeSource& reader,
              const std::string& identity, const std::set<std::string>& devices, bool sparse_air) {
    const auto record = tiles/(w.id+".json"), archive = tiles/(w.id+".npz");
    if (sparse_air && fs::is_regular_file(fs::symlink_status(record)) && !fs::exists(fs::symlink_status(archive))) {
        Json saved;
        try {
            saved = read_json(record);
            if (saved.at("run_sha256").str() != identity ||
                !devices.contains(saved.at("device").str()) ||
                !saved.has("air") || !saved.at("air").boolean() ||
                !saved.at("sha256").str().empty()) return false;
        } catch (const std::exception&) {
            return false;
        }
        const auto bytes = window_bytes(reader, w);
        return saved.at("ct_sha256").str() == sha256(bytes.data(), bytes.size());
    }
    if (!fs::is_regular_file(fs::symlink_status(record)) ||
        !fs::is_regular_file(fs::symlink_status(archive))) return false;
    Json saved;
    try {
        saved = read_json(record);
        if (saved.at("run_sha256").str() != identity ||
            !devices.contains(saved.at("device").str())) return false;
    } catch (const std::exception&) {
        return false;
    }
    const auto bytes = window_bytes(reader, w);
    return saved.dump() == window_record(w, identity, saved.at("device").str(),
                                         sha256(bytes.data(), bytes.size()), file_hash(archive)).dump();
}

struct Batch {
    std::vector<const Window*> windows;
    std::vector<std::vector<U8>> ct;
    std::vector<U8> air;
};

struct Reply {
    const Window* window = nullptr;
    std::vector<U8> archive;
    std::string ct_sha256, device;
    bool air = false;
};

// --- sign synchronisation over the window grid ---------------------------------------

struct Reduced {
    Dims nodes{}, lo{}; // lattice nodes and lattice offset
    Index embedding_channels = 0;
    bool is_air = false;
    std::vector<float> probability, feather, phase;
    std::vector<std::array<float,3>> normal;
    std::vector<std::array<double,3>> gradient;
};

Reduced load_reduced(const Path& archive, const Window& w, Index ratio, const Dims& base) {
    Reduced r;
    for (int d = 0; d < 3; ++d) {
        r.nodes[d] = (w.shape[d]+ratio-1)/ratio;
        r.lo[d] = (w.lo[d]-base[d])/ratio;
    }
    // AFV consumes the optional embedding after publication. Check the entire
    // member now, at its stored width, and release it before loading the maps.
    const auto keys = npz_keys(archive);
    if (std::find(keys.begin(), keys.end(), "embedding") != keys.end()) {
        r.embedding_channels = arrays::npz_vectors(archive, "embedding", r.nodes)(0).size();
        require(r.embedding_channels >= 2, "expected at least two winding embedding channels");
    }
    const auto prob = load_npz(archive, "surface_prob");
    require(prob.shape.size() == 3, "winding tile probability must be ZYX");
    require(std::equal(r.nodes.begin(), r.nodes.end(), prob.shape.begin()), "winding tile has the wrong node count");
    const auto count = prob.data.size();
    const auto take = [&](const char* key, Index channels) {
        auto a = load_npz(archive, key);
        auto expected = prob.shape;
        if (channels != 1) expected.push_back(channels);
        require(a.shape == expected, std::string("winding tile member mismatch: ") + key);
        return a;
    };
    const auto feather = take("feather", 1), phase = take("phase", 1);
    const auto normal = take("normal_xyz", 3), gradient = take("grad_phi_xyz", 3);
    r.probability.resize(count);
    r.feather.resize(count);
    r.phase.resize(count);
    r.normal.resize(count);
    r.gradient.resize(count);
    for (Index i = 0; i < count; ++i) {
        require(prob.data[i] >= 0 && prob.data[i] <= 1 && feather.data[i] >= 0 &&
                std::isfinite(float(feather.data[i])) && std::isfinite(float(phase.data[i])),
                "invalid winding probability, feather or phase");
        r.probability[i] = float(prob.data[i]);
        r.feather[i] = float(feather.data[i]);
        r.phase[i] = float(phase.data[i]);
        for (int d = 0; d < 3; ++d) {
            require(std::isfinite(float(normal.data[3*i+d])) && std::isfinite(gradient.data[3*i+d]),
                    "invalid winding normal or gradient");
            r.normal[i][d] = float(normal.data[3*i+d]);
            r.gradient[i][d] = gradient.data[3*i+d];
        }
    }
    return r;
}

// Signed Z2 affinity on the shared nodes, as compute_overlap_coupling in the
// Python core: feather times probability of both tiles, direction agreement
// and centred phase correlation.
double coupling(const Reduced& a, const Reduced& b, bool robust) {
    if (a.is_air || b.is_air) return 0;
    Dims lo{}, end{};
    for (int d = 0; d < 3; ++d) {
        lo[d] = std::max(a.lo[d], b.lo[d]);
        end[d] = std::min(a.lo[d]+a.nodes[d], b.lo[d]+b.nodes[d]);
        if (end[d] <= lo[d]+1) return 0;
    }
    const auto index = [](const Reduced& t, Index z, Index y, Index x) {
        return ((z-t.lo[0])*t.nodes[1] + (y-t.lo[1]))*t.nodes[2] + (x-t.lo[2]);
    };
    const auto overlap = [&](const auto& accumulate) {
        for (Index z = lo[0]; z < end[0]; ++z)
            for (Index y = lo[1]; y < end[1]; ++y)
                for (Index x = lo[2]; x < end[2]; ++x) {
                    const auto i = index(a, z, y, x), j = index(b, z, y, x);
                    double w = double(a.feather[i])*b.feather[j]*a.probability[i]*b.probability[j];
                    if (robust) w *= prep::robust_weight(a.probability[i], b.probability[j]);
                    if (w > 0) accumulate(i, j, w);
                }
    };
    prep::Moments moments;
    overlap([&](Index i, Index j, double w) {
        const auto& u = a.normal[i];
        const auto& v = b.normal[j];
        moments.add({u[0],u[1],u[2],0,0,0,0,a.phase[i]}, {v[0],v[1],v[2],0,0,0,0,b.phase[j]}, w);
    });
    if (!moments.centre()) return 0;
    overlap([&](Index i, Index j, double w) { moments.covariance(a.phase[i], b.phase[j], w); });
    return moments.score();
}

struct Outward {
    double weight = 0, position[2]{}, dot = 0, gradient[2]{};
    prep::Radial radial;  // Squared-probability outward coherence sums for robust synchronisation.
};

// Probability-weighted sums for the radial flux of the phase gradient in XY.
Outward outward_sums(const Reduced& r, const Settings& s, const Dims& base) {
    Outward o;
    const double h = s.voxel*double(s.ratio);
    Index i = 0;
    for (Index z = 0; z < r.nodes[0]; ++z)
        for (Index y = 0; y < r.nodes[1]; ++y)
            for (Index x = 0; x < r.nodes[2]; ++x, ++i) {
                const double w = r.probability[i];
                if (!(w > 0)) continue;
                const double px = s.origin[0] + double(base[2])*s.voxel + double(r.lo[2]+x)*h;
                const double py = s.origin[1] + double(base[1])*s.voxel + double(r.lo[1]+y)*h;
                const double gx = w*r.gradient[i][0], gy = w*r.gradient[i][1];
                o.weight += w;
                o.position[0] += w*px;
                o.position[1] += w*py;
                o.gradient[0] += gx;
                o.gradient[1] += gy;
                o.dot += gx*px + gy*py;
                if (w >= 0.2) o.radial.add(px, py, r.normal[i][0], r.normal[i][1], double(r.feather[i])*w*w);
            }
    return o;
}

Json synchronise(const Settings& s, const Path& tiles, std::vector<int>& signs, Index threads, bool sealed) {
    const auto n = s.windows.size();
    Dims base{};
    for (int d = 0; d < 3; ++d) {
        base[d] = s.windows[0].lo[d];
        for (const auto& w : s.windows) base[d] = std::min(base[d], w.lo[d]);
    }
    // Windows grouped by their reduced-lattice Z start. Overlap discovery uses
    // exact reduced-lattice bounding boxes rather than parsed window IDs.
    std::vector<Dims> node_lo(n), node_hi(n);
    Index cell_y = 1, cell_x = 1;
    std::map<Index, std::vector<Index>> layers;
    for (Index i = 0; i < n; ++i) {
        const auto& w = s.windows[i];
        for (int d = 0; d < 3; ++d) {
            const Index sz = (w.shape[d] + s.ratio - 1) / s.ratio;
            node_lo[i][d] = (w.lo[d] - base[d]) / s.ratio;
            node_hi[i][d] = node_lo[i][d] + sz;
        }
        cell_y = std::max(cell_y, node_hi[i][1] - node_lo[i][1]);
        cell_x = std::max(cell_x, node_hi[i][2] - node_lo[i][2]);
        layers[node_lo[i][0]].push_back(i);
    }
    std::vector<prep::Edge> edges;
    std::vector<Outward> sums(n);
    std::map<Index, std::unique_ptr<Reduced>> loaded;
    std::map<std::pair<Index, Index>, std::vector<Index>> grid;
    std::optional<Index> embedding_channels;
    std::mutex guard;
    for (const auto& [z, members] : layers) {
        // Evict loaded windows that cannot share a >1-node Z overlap with this or later layers.
        for (auto it = loaded.begin(); it != loaded.end();) {
            const Index idx = it->first;
            if (node_hi[idx][0] <= z + 1) {
                const auto cell = std::make_pair(node_lo[idx][1] / cell_y, node_lo[idx][2] / cell_x);
                if (const auto git = grid.find(cell); git != grid.end()) {
                    auto& vec = git->second;
                    vec.erase(std::remove(vec.begin(), vec.end(), idx), vec.end());
                    if (vec.empty()) grid.erase(git);
                }
                it = loaded.erase(it);
            } else {
                ++it;
            }
        }
        std::vector<std::unique_ptr<Reduced>> fresh(members.size());
        std::atomic<Index> next{0};
        std::exception_ptr error;
        const auto load = [&] {
            try {
                for (Index k; (k = next.fetch_add(1)) < members.size();) {
                    const auto& w = s.windows[members[k]];
                    const auto arch_path = tiles/(w.id+".npz");
                    const auto rec_path = tiles/(w.id+".json");
                    if (s.sparse_air && !fs::exists(fs::symlink_status(arch_path)) &&
                        fs::is_regular_file(fs::symlink_status(rec_path))) {
                        const auto rec = read_json(rec_path);
                        if (rec.has("air") && rec.at("air").boolean()) {
                            Reduced empty;
                            empty.is_air = true;
                            for (int d = 0; d < 3; ++d) {
                                empty.nodes[d] = (w.shape[d]+s.ratio-1)/s.ratio;
                                empty.lo[d] = (w.lo[d]-base[d])/s.ratio;
                            }
                            fresh[k] = std::make_unique<Reduced>(std::move(empty));
                            sums[members[k]] = Outward{};
                            continue;
                        }
                    }
                    try {
                        fresh[k] = std::make_unique<Reduced>(load_reduced(arch_path, w, s.ratio, base));
                    } catch (const std::runtime_error& e) {
                        // A malformed provider reply still has a matching SHA.
                        // Do not reuse that reply forever on an interrupted run.
                        if (!sealed) fs::remove(rec_path);
                        throw std::runtime_error("invalid winding tile " + w.id + ": " + e.what());
                    }
                    sums[members[k]] = outward_sums(*fresh[k], s, base);
                    fresh[k]->gradient.clear();
                    fresh[k]->gradient.shrink_to_fit();
                }
            } catch (...) {
                std::lock_guard lock(guard);
                if (!error) error = std::current_exception();
                next = members.size();
            }
        };
        {
            std::vector<std::jthread> pool;
            for (Index t = 1; t < std::min(threads, members.size()); ++t) pool.emplace_back(load);
            load();
            for (auto& t : pool) t.join();
        }
        if (error) std::rethrow_exception(error);
        for (Index k = 0; k < members.size(); ++k) {
            if (!fresh[k]->is_air) {
                const auto channels = fresh[k]->embedding_channels;
                if (embedding_channels && *embedding_channels != channels) {
                    // No tile can establish which layout was correct. Keep the
                    // archives for inspection, but retry the whole unsealed grid.
                    if (!sealed) for (const auto& w : s.windows) fs::remove(tiles/(w.id+".json"));
                    throw std::runtime_error("inconsistent winding embedding channels at " + s.windows[members[k]].id);
                }
                embedding_channels = channels;
            }
            const Index idx = members[k];
            loaded[idx] = std::move(fresh[k]);
            grid[{node_lo[idx][1] / cell_y, node_lo[idx][2] / cell_x}].push_back(idx);
        }
        // Pairs with an overlapping partner in this layer or an active earlier layer, each pair once.
        std::vector<std::pair<Index, Index>> pairs;
        for (const auto i : members) {
            const Index by_lo = (node_lo[i][1] / cell_y > 0) ? (node_lo[i][1] / cell_y - 1) : 0;
            const Index by_hi = (node_hi[i][1] - 1) / cell_y;
            const Index bx_lo = (node_lo[i][2] / cell_x > 0) ? (node_lo[i][2] / cell_x - 1) : 0;
            const Index bx_hi = (node_hi[i][2] - 1) / cell_x;
            for (Index by = by_lo; by <= by_hi; ++by) {
                for (Index bx = bx_lo; bx <= bx_hi; ++bx) {
                    const auto it = grid.find({by, bx});
                    if (it == grid.end()) continue;
                    for (const Index j : it->second) {
                        if (node_lo[j][0] == z && j <= i) continue;
                        bool overlaps = true;
                        for (int d = 0; d < 3; ++d) {
                            const Index lo = std::max(node_lo[i][d], node_lo[j][d]);
                            const Index hi = std::min(node_hi[i][d], node_hi[j][d]);
                            if (hi <= lo + 1) { overlaps = false; break; }
                        }
                        if (overlaps) pairs.emplace_back(std::min(i, j), std::max(i, j));
                    }
                }
            }
        }
        std::sort(pairs.begin(), pairs.end());
        pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
        std::vector<double> weights(pairs.size());
        next = 0;
        const auto couple = [&] {
            try {
                for (Index k; (k = next.fetch_add(1)) < pairs.size();)
                    weights[k] = coupling(*loaded.at(pairs[k].first), *loaded.at(pairs[k].second), s.robust_sync);
            } catch (...) {
                std::lock_guard lock(guard);
                if (!error) error = std::current_exception();
                next = pairs.size();
            }
        };
        {
            std::vector<std::jthread> pool;
            for (Index t = 1; t < std::min(threads, pairs.size()); ++t) pool.emplace_back(couple);
            couple();
            for (auto& t : pool) t.join();
        }
        if (error) std::rethrow_exception(error);
        for (Index k = 0; k < pairs.size(); ++k)
            if (weights[k] != 0) edges.push_back({pairs[k].first, pairs[k].second, weights[k]});
    }
    // The solver orders ties by manifest index, as the Python spanning forest does.
    std::sort(edges.begin(), edges.end(), [](const prep::Edge& a, const prep::Edge& b) {
        return std::tie(a.i, a.j) < std::tie(b.i, b.j);
    });
    const auto pair_count = edges.size();
    std::vector<double> coherence;
    if (s.robust_sync) {
        std::vector<prep::Radial> radial;
        radial.reserve(n);
        for (const auto& o : sums) radial.push_back(o.radial);
        coherence = prep::outward_coherence(radial);
    }
    signs = prep::sync_tiles(n, edges, coherence);
    Index frustrated = 0;
    double total = 0, satisfied = 0;
    for (const auto& [i, j, w] : edges) {
        total += std::abs(w);
        if (w*signs[i]*signs[j] >= 0) satisfied += std::abs(w);
        else ++frustrated;
    }
    // Turn the whole grid so phase increases away from the axis, like the merge's radial_xy anchor.
    double weight = 0, cx = 0, cy = 0;
    for (const auto& o : sums) {
        weight += o.weight;
        cx += o.position[0];
        cy += o.position[1];
    }
    Json::Object outward;
    if (weight > 0) {
        cx /= weight;
        cy /= weight;
        double flux = 0;
        for (Index i = 0; i < n; ++i)
            flux += signs[i]*(sums[i].dot - cx*sums[i].gradient[0] - cy*sums[i].gradient[1]);
        const bool flip = flux < 0;
        if (flip) for (auto& sign : signs) sign = -sign;
        outward["applied"] = Json(true);
        outward["center_xy"] = Json(Json::List{real(cx), real(cy)});
        outward["flux_xy"] = real(flux);
        outward["flipped"] = Json(flip);
    } else {
        outward["applied"] = Json(false);
        outward["reason"] = Json(std::string("no surface"));
    }
    Json::Object audit;
    audit["mode"] = Json(std::string("native_window_grid"));
    audit["tile_count"] = whole(n);
    audit["embedding_channels"] = whole(embedding_channels.value_or(0));
    audit["overlap_edges"] = whole(pair_count);
    audit["frustrated_edges"] = whole(frustrated);
    audit["frustrated_edge_fraction"] = real(pair_count ? double(frustrated)/double(pair_count) : 0.);
    audit["total_affinity_weight"] = real(total);
    audit["satisfied_affinity_weight"] = real(satisfied);
    audit["global_gauge_authority"] = Json(std::string("outward_radial_xy"));
    audit["outward"] = Json(std::move(outward));
    if (s.robust_sync) audit["robust_sync"] = Json(true);
    return Json(std::move(audit));
}

} // namespace

std::string winding_stream(const Path& config, const Path& provider, const Path& checkpoint,
                           const std::string& selection, const RunOptions& options, const Path& precision_profile) {
    require(!options.keep_sweeps,"winding inference has no sweep retention");
    const bool tune = selection=="auto";
    const auto devices = tune ? host::automatic(host::discover(),true) : selection;
    require(provider.is_absolute() && !access(provider.c_str(), X_OK),
            "the provider must be an executable absolute path");
    require(valid_sha(options.binary_sha256), "invalid winding caller identity");
    const auto root = fs::absolute(options.output);
    const auto folder = root/"winding-surface", tiles = folder/"tiles";
    transaction::Lease lease(folder, false);
    const auto manifest = folder/"winding_tiles.json", receipt = folder/"winding_receipt.json";
    const bool sealed = fs::exists(fs::symlink_status(manifest));
    const auto plan_hash = file_hash(folder/"PLAN.json"), config_hash = file_hash(config);
    const auto s = parse(config, root);
    Json::Object result;
    std::vector<std::string> names;
    for (std::size_t at = 0; at <= devices.size();) {
        const auto end = std::min(devices.find(',', at), devices.size());
        names.push_back(devices.substr(at, end-at));
        require(!names.back().empty() && names.size() <= 16, "invalid device list");
        at = end+1;
    }
    const VolumeSource& reader = s.ct_source;
    const auto& extent = reader.shape();
    require(extent.size() == 3, "winding stream needs rank-three ZYX uint8 CT");
    for (const auto& w : s.windows)
        for (int d = 0; d < 3; ++d)
            require(w.lo[d] <= extent[d] && w.shape[d] <= extent[d]-w.lo[d],
                    "winding window outside the CT");
    if (!sealed) fs::create_directories(tiles);
    require(fs::is_directory(fs::symlink_status(tiles)), "invalid winding tile directory");
    const auto weights = file_hash(checkpoint), launcher = file_hash(provider);
    const auto profile = stream::precision_profile(precision_profile);
    const auto profile_hash = profile.empty() ? std::string{} : file_hash(profile);
    const auto begin = Clock::now();
    const auto stop = [&] { return bool(options.stop && options.stop()); };
    const auto pause = [&](Index completed) {
        return Json(Json::Object{{"status", Json(std::string("PAUSED"))},
             {"windows_done", whole(completed)}, {"windows", whole(s.windows.size())}}).dump();
    };
    if (stop()) return pause(0);
    // Repeating a device only changes concurrency. Pin the distinct profiles.
    const std::set<std::string> profiles(names.begin(), names.end());
    Json::List devices_used;
    for (const auto& name : profiles) devices_used.emplace_back(name);
    Json implementation;
    try {
        implementation = runtime(provider, profiles, s.engine, stop, tune, profile, options.checkpoint_sha256);
    } catch (...) {
        if (stop()) return pause(0);
        throw;
    }
    const bool reusable = !implementation.is_null();
    require(profile.empty() || reusable, "a precision profile requires provider identity");
    result["requested_engine"] = Json(s.engine);
    result["effective_engine"] = Json();
    if (reusable) {
        const auto& info = implementation.at("devices");
        const auto& first = info.at(*profiles.begin());
        for (const auto& name : profiles) {
            const auto& other = info.at(name);
            require(profile.empty() ? !other.has("precision_profile_sha256") :
                    other.has("profile_sha256") && other.has("precision_profile_sha256") &&
                    other.at("precision_profile_sha256").str() == profile_hash, "winding precision profile differs");
            require(other.at("precision").str() == first.at("precision").str() &&
                    other.at("engine").str() == first.at("engine").str(),
                    "winding workers disagree on precision or engine; select a common profile");
        }
        result["effective_engine"] = first.at("engine");
        result["precision"] = first.at("precision");
    }
    const Json identity(Json::Object{
        {"schema", Json(std::string("sprezzatura-winding-run-v2"))},
        {"model", Json(std::string(recipe_name))}, {"binary_sha256", Json(options.binary_sha256)},
        {"plan_sha256", Json(plan_hash)}, {"checkpoint_sha256", Json(weights)},
        {"provider_sha256", Json(launcher)}, {"runtime", implementation},
        {"devices", Json(std::move(devices_used))}, {"engine", Json(s.engine)}, {"batch", whole(s.batch)},
        {"ct_path_sha256", Json(digest(reader.source_id()))},
        {"ct_shape_zyx", triple({extent[0], extent[1], extent[2]})}});
    const auto run_hash = digest(identity.dump());
    auto confirm = [&] {
        if (s.paged && fs::file_size(folder/"PLAN.json")<=(16U<<20)) {
            const auto plan=read_json(folder/"PLAN.json");
            if (plan.at("schema").str()=="winding-surface-scroll-paged-v1")
                winding_pages::visit(plan,folder,true,[](const auto&,const auto&,const auto&){});
        }
        reader.verify_pin();
        require(file_hash(folder/"PLAN.json") == plan_hash && file_hash(config) == config_hash &&
                file_hash(provider) == launcher && file_hash(checkpoint) == weights &&
                (profile.empty() || file_hash(profile) == profile_hash),
                "winding inputs changed during inference");
    };

    std::vector<const Window*> todo;
    for (const auto& w : s.windows) {
        if (stop()) return pause(0);
        if (!reusable || !retained(tiles, w, reader, run_hash, profiles, s.sparse_air)) {
            require(!sealed, "incompatible or damaged published winding grid, use a new plan directory");
            todo.push_back(&w);
        }
    }
    const Index kept = s.windows.size()-todo.size();
    events::Stage watched("winding");
    events::log_info("winding", "starting winding stream",
                     R"({"devices":)" + quote_json(devices) +
                     R"(,"workers":)" + std::to_string(names.size()) +
                     R"(,"windows_total":)" + std::to_string(s.windows.size()) +
                     R"(,"windows_kept":)" + std::to_string(kept) +
                     R"(,"windows_todo":)" + std::to_string(todo.size()) +
                     R"(,"batch":)" + std::to_string(s.batch) +
                     R"(,"sparse_air":)" + (s.sparse_air ? "true" : "false") +
                     R"(,"robust_sync":)" + (s.robust_sync ? "true" : "false") + "}");
    result["reusable"] = Json(reusable);
    std::stable_sort(todo.begin(), todo.end(),
                     [](const Window* a, const Window* b) { return a->shape < b->shape; });
    std::vector<std::vector<const Window*>> batches;
    for (Index i = 0; i < todo.size();) {
        std::vector<const Window*> batch{todo[i++]};
        while (i < todo.size() && batch.size() < s.batch && todo[i]->shape == batch[0]->shape)
            batch.push_back(todo[i++]);
        batches.push_back(std::move(batch));
    }

    std::atomic<Index> done{0}, air{0}, read_ns{0}, write_ns{0};
    struct WrittenHashes {
        std::string archive_sha256;
        std::string record_sha256;
    };
    std::mutex written_meta_guard;
    std::map<std::string, WrittenHashes> written_meta;
    double load = 0;
    if (!batches.empty()) {
        const auto stage = folder/"stage";
        fs::create_directories(stage);
        std::vector<std::unique_ptr<Worker>> workers;
        for (const auto& name : names)
            workers.push_back(std::make_unique<Worker>(provider, checkpoint, name, stage, s, implementation,
                                                       stop, tune, profile, options.checkpoint_sha256,
                                                       options.worker_env));
        const auto paused = [&] {
            events::log_warn("winding", "winding stream paused",
                             R"({"done":)" + std::to_string(kept + done.load()) +
                             R"(,"total":)" + std::to_string(s.windows.size()) + "}");
            watched.done("paused");
            return pause(kept+done);
        };
        try {
            for (auto& worker : workers) worker->ready();
        } catch (...) {
            if (stop()) return paused();
            throw;
        }
        load = seconds(begin);
        {
            char load_buf[64]{};
            (void)std::snprintf(load_buf, sizeof load_buf, "%.3f", load);
            events::log_info("winding", std::string("winding model workers ready in ") + load_buf + " s",
                             R"({"workers":)" + std::to_string(workers.size()) +
                             R"(,"load_seconds":)" + load_buf + "}");
        }

        Index largest = 0;
        for (const auto& group : batches) {
            const auto& shape = group.front()->shape;
            largest = std::max(largest,group.size()*shape[0]*shape[1]*shape[2]);
        }
        const Index depth = host::inspect().depth(largest,workers.size());
        host::Lookahead lookahead(depth);
        const Index readers = std::min({s.readers, depth*s.batch, todo.size()});
        result["readers"] = whole(readers);
        result["writers"] = whole(s.writers);
        result["read_ahead_batches"] = whole(depth);
        Channel<Batch> ready(1, "winding stream");
        Channel<Reply> written(4*s.writers*s.batch, "winding stream");
        std::exception_ptr error;
        std::mutex guard;
        const auto fail = [&] {
            std::lock_guard lock(guard);
            if (!error) error = std::current_exception();
            ready.abort();
            written.abort();
        };
        std::thread producer([&] {
            try {
                // Issue CT reads across batch boundaries, but keep the original
                // grouping and FIFO dispatch. Futures own their decoded bytes.
                using Input = std::pair<std::vector<U8>, U8>;
                stream::ReadPool<Input> pool(readers);
                std::deque<std::future<Input>> pending;
                Index next = 0;
                auto sample_at = Clock::now()+std::chrono::seconds(1);
                for (Index i=0; i<batches.size() && !stop(); ++i) {
                    const auto t0 = Clock::now();
                    if (t0>=sample_at) {
                        lookahead.sample(host::inspect().depth(largest,workers.size()));
                        sample_at=t0+std::chrono::seconds(1);
                    }
                    while (next < batches.size() && next-i < lookahead.depth) {
                        for (const auto* w : batches[next]) {
                            pending.push_back(pool.submit([&,w]() -> Input {
                                auto bytes = window_bytes(reader, *w);
                                const auto [low, high] = std::minmax_element(bytes.begin(), bytes.end());
                                const bool invalid = s.invalid && *low == *s.invalid && *high == *s.invalid;
                                const bool dark = s.air_max && double(*high) <= *s.air_max;
                                return {std::move(bytes), U8(invalid || dark)};
                            }));
                        }
                        ++next;
                    }
                    const auto& windows = batches[i];
                    Batch b{windows, {}, {}};
                    b.ct.reserve(windows.size());
                    b.air.reserve(windows.size());
                    for (Index k=0; k<windows.size(); ++k) {
                        auto input = pending.front().get();
                        pending.pop_front();
                        b.ct.push_back(std::move(input.first));
                        b.air.push_back(input.second);
                    }
                    read_ns += Index(seconds(t0)*1e9);
                    ready.push(std::move(b));
                }
                ready.close();
            } catch (...) { fail(); }
        });
        std::atomic<Index> active{workers.size()};
        std::vector<std::thread> dispatchers;
        std::vector<std::thread> writers;
        Index last_report = 0;
        std::mutex report_guard;
        try {
            for (Index i = 0; i < workers.size(); ++i)
                dispatchers.emplace_back([&, w = workers[i].get(), device = names[i]] {
                    try {
                        Batch b;
                        while (ready.pop(b)) {
                            if (s.sparse_air) {
                                std::vector<const Window*> live_w;
                                std::vector<std::vector<U8>> live_ct;
                                std::vector<U8> live_air;
                                std::vector<Index> live_pos;
                                for (Index k = 0; k < b.windows.size(); ++k) {
                                    if (!b.air[k]) {
                                        live_w.push_back(b.windows[k]);
                                        live_ct.push_back(std::move(b.ct[k]));
                                        live_air.push_back(0);
                                        live_pos.push_back(k);
                                    }
                                }
                                std::vector<std::vector<U8>> archives(b.windows.size());
                                if (!live_w.empty()) {
                                    auto live_arch = w->reduce(live_w, live_ct, live_air);
                                    for (Index j = 0; j < live_pos.size(); ++j) {
                                        archives[live_pos[j]] = std::move(live_arch[j]);
                                        b.ct[live_pos[j]] = std::move(live_ct[j]);
                                    }
                                }
                                for (Index k = 0; k < b.windows.size(); ++k) {
                                    if (b.air[k]) {
                                        ++air;
                                        written.push({b.windows[k], {}, sha256(b.ct[k].data(), b.ct[k].size()), device, true});
                                    } else {
                                        written.push({b.windows[k], std::move(archives[k]),
                                                      sha256(b.ct[k].data(), b.ct[k].size()), device, false});
                                    }
                                }
                            } else {
                                auto archives = w->reduce(b.windows, b.ct, b.air);
                                for (Index k = 0; k < b.windows.size(); ++k) {
                                    if (b.air[k]) ++air;
                                    written.push({b.windows[k], std::move(archives[k]),
                                                  sha256(b.ct[k].data(), b.ct[k].size()), device, b.air[k] != 0});
                                }
                            }
                        }
                    } catch (...) { fail(); }
                    if (--active == 0) written.close();
                });
            for (Index t = 0; t < s.writers; ++t)
                writers.emplace_back([&] {
                    try {
                        Reply r;
                        while (written.pop(r)) {
                            const auto t0 = Clock::now();
                            const auto& w = *r.window;
                            const bool do_sync = !s.fast_fsync;
                            if (s.sparse_air && r.air) {
                                auto rec_obj = Json::Object{
                                    {"schema", Json(std::string("sprezzatura-winding-window-v2"))},
                                    {"id", Json(w.id)}, {"lo_zyx", triple(w.lo)}, {"shape_zyx", triple(w.shape)},
                                    {"device", Json(r.device)}, {"run_sha256", Json(run_hash)},
                                    {"ct_sha256", Json(r.ct_sha256)}, {"air", Json(true)}, {"sha256", Json(std::string())}};
                                const std::string rec_text = Json(std::move(rec_obj)).dump() + "\n";
                                write_text(tiles/(w.id+".json"), rec_text, do_sync);
                                std::lock_guard lock(written_meta_guard);
                                written_meta.emplace(w.id, WrittenHashes{std::string(), digest(rec_text)});
                            } else {
                                require(!r.archive.empty(), "empty winding tile archive");
                                const auto archive = tiles/(w.id+".npz");
                                const auto arch_hash = sha256(r.archive.data(), r.archive.size());
                                write_atomic(archive, r.archive.data(), r.archive.size(), do_sync);
                                const auto record = window_record(w, run_hash, r.device, r.ct_sha256, arch_hash);
                                const std::string rec_text = record.dump() + "\n";
                                write_text(tiles/(w.id+".json"), rec_text, do_sync);
                                std::lock_guard lock(written_meta_guard);
                                written_meta.emplace(w.id, WrittenHashes{arch_hash, digest(rec_text)});
                            }
                            write_ns += Index(seconds(t0)*1e9);
                            const auto count = ++done;
                            std::lock_guard lock(report_guard);
                            if (count == todo.size() || count >= last_report+200) {
                                last_report = count;
                                char msg[192];
                                (void)std::snprintf(msg, sizeof msg,
                                                    "{\"windows\":%zu,\"of\":%zu,\"air\":%zu,\"seconds\":%.1f}",
                                                    kept+count, s.windows.size(), air.load(), seconds(begin));
                                events::emit_diagnostic(events::Level::info, "winding", msg);
                                events::progress("winding", kept+count, s.windows.size());
                            }
                        }
                    } catch (...) { fail(); }
                });
        } catch (...) {
            // A host can refuse a new thread while other stages wait on queues.
            fail();
        }
        producer.join();
        for (auto& t : dispatchers) t.join();
        for (auto& t : writers) t.join();
        if (error) {
            if (stop()) return paused();
            std::rethrow_exception(error);
        }
        result["read_ahead_peak"] = whole(lookahead.peak);
        result["read_ahead_changes"] = whole(lookahead.changes);
        for (auto& worker : workers) worker->finish();
        if (s.fast_fsync && !sealed) transaction::sync_path(tiles);
        std::error_code ec;
        fs::remove_all(stage, ec);
        if (done != todo.size()) return paused();
    }
    const auto infer_seconds = seconds(begin);

    const auto t_sync = Clock::now();
    events::log_info("winding", "synchronising tile signs",
                     R"({"windows":)" + std::to_string(s.windows.size()) +
                     R"(,"threads":)" + std::to_string(host::inspect().threads) + "}");
    std::vector<int> signs;
    const Index threads = host::inspect().threads;
    auto audit = synchronise(s, tiles, signs, threads, sealed);
    events::log_info("winding", "sign synchronisation complete", audit.dump());
    const double h = s.voxel*double(s.ratio);
    Json::List items, sign_list, pages;
    std::string record_hashes;
    for (Index i = 0; i < s.windows.size(); ++i) {
        const auto& w = s.windows[i];
        Json::Object item;
        item["id"] = Json(w.id);
        item["path"] = Json("tiles/"+w.id+".npz");
        std::string archive_hash, rec_file_hash;
        const auto cached = written_meta.find(w.id);
        if (!sealed && cached != written_meta.end()) {
            archive_hash = cached->second.archive_sha256;
            rec_file_hash = cached->second.record_sha256;
        } else {
            const auto record_path = tiles/(w.id+".json");
            const auto record = read_json(record_path);
            if (s.sparse_air && record.has("air") && record.at("air").boolean()) {
                require(record.at("sha256").str().empty() && record.at("run_sha256").str() == run_hash,
                        "winding air record changed during synchronisation");
                archive_hash.clear();
            } else {
                archive_hash = file_hash(tiles/(w.id+".npz"));
                require(record.at("sha256").str() == archive_hash && record.at("run_sha256").str() == run_hash,
                        "winding tile changed during synchronisation");
            }
            rec_file_hash = file_hash(record_path);
        }
        record_hashes += rec_file_hash;
        item["sha256"] = Json(archive_hash);
        if (s.sparse_air && archive_hash.empty()) item["air"] = Json(true);
        item["origin_xyz"] = Json(Json::List{real(s.origin[0]+double(w.lo[2])*s.voxel),
                                             real(s.origin[1]+double(w.lo[1])*s.voxel),
                                             real(s.origin[2]+double(w.lo[0])*s.voxel)});
        item["shape_zyx"] = triple({(w.shape[0]+s.ratio-1)/s.ratio, (w.shape[1]+s.ratio-1)/s.ratio,
                                    (w.shape[2]+s.ratio-1)/s.ratio});
        Json sign(Json::Number{std::to_string(signs[i])});
        if (!s.paged) {
            items.emplace_back(std::move(item));
            sign_list.emplace_back(std::move(sign));
        } else {
            items.emplace_back(Json::List{Json(std::move(item)),std::move(sign)});
            if (items.size()==winding_pages::width || i+1==s.windows.size()) {
                if (stop()) return pause(s.windows.size());
                const auto path=winding_pages::name(folder,false,pages.size());
                const auto data=Json(std::move(items)).dump()+"\n";
                items.clear();
                require(data.size()<=(16U<<20),"oversized signed tile page");
                const auto hash=digest(data);
                if (sealed) {
                    require(fs::is_regular_file(fs::symlink_status(path)) && file_hash(path)==hash,
                            "damaged signed tile page");
                } else write_text(path,data);
                pages.emplace_back(hash);
            }
        }
    }
    Json::Object document;
    document["schema"] = Json(std::string("winding-tiles-v1"));
    document["frame"] = Json(s.frame);
    document["voxel_um"] = real(h);
    document["spacing_xyz"] = Json(Json::List{real(h), real(h), real(h)});
    document["model"] = Json(std::string(recipe_name));
    document["checkpoint_sha256"] = Json(weights);
    if (s.paged) {
        document["schema"]=Json(std::string("winding-tiles-paged-v1"));
        document["count"]=whole(s.windows.size());
        document["pages"]=Json(std::move(pages));
    } else {
        document["tiles"] = Json(std::move(items));
        document["tile_signs"] = Json(std::move(sign_list));
    }
    document["sync"] = audit;
    const auto text = Json(std::move(document)).dump() + "\n";
    const Json proof(Json::Object{{"schema", Json(std::string("sprezzatura-winding-receipt-v1"))},
        {"identity", identity}, {"records_sha256", Json(digest(record_hashes))},
        {"manifest_sha256", Json(digest(text))}});
    if (stop()) return pause(s.windows.size());
    confirm();
    if (sealed) {
        require(file_hash(manifest) == digest(text) && file_hash(receipt) == digest(proof.dump() + "\n"),
                "damaged winding manifest or receipt");
    } else {
        // Publish the manifest last. A crash before this point leaves only a partial grid.
        write_text(receipt, proof.dump() + "\n");
        write_text(manifest, text);
    }
    result["receipt"] = Json(receipt.string());

    result["status"] = Json(std::string("READY"));
    result["manifest"] = Json(manifest.string());
    result["windows"] = whole(s.windows.size());
    result["windows_inferred"] = whole(done);
    result["windows_kept"] = whole(kept);
    events::log_info("winding", "winding stream ready",
                     R"({"windows":)" + std::to_string(s.windows.size()) +
                     R"(,"inferred":)" + std::to_string(done.load()) +
                     R"(,"kept":)" + std::to_string(kept) +
                     R"(,"air":)" + std::to_string(air.load()) + "}");
    watched.done("ok");
    result["air_windows"] = whole(air);
    result["devices"] = whole(names.size());
    Json::Object timing;
    timing["model_load_seconds"] = real(load);
    timing["inference_seconds"] = real(infer_seconds);
    timing["read_seconds"] = real(double(read_ns)*1e-9);
    timing["write_seconds"] = real(double(write_ns)*1e-9);
    timing["sync_seconds"] = real(seconds(t_sync));
    result["timing"] = Json(std::move(timing));
    result["sync"] = audit;
    if (reader.is_remote()) {
        result["remote_sources"] = Json(Json::Object{{"ct", reader.remote_receipt_json()}});
    }
    return Json(result).dump();
}

} // namespace wf::flow
