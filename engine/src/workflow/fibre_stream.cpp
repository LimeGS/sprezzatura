#include "wf/fibre_stream.hpp"
#include "wf/arrays.hpp"
#include "wf/events.hpp"
#include "wf/json.hpp"
#include "wf/qual.hpp"
#include "wf/ridge.hpp"
#include "wf/volume_source.hpp"
#include "arrays_detail.hpp"
#include "stream_worker.hpp"
#include "host_budget.hpp"
#include "system_error.hpp"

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
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <poll.h>
#include <spawn.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <zlib.h>

extern char** environ;

namespace wf::flow {
namespace {
namespace fs = std::filesystem;
using U8 = unsigned char;
using Index = std::size_t;
using Dims = std::array<Index,3>; // ZYX
using arrays::require;
using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point from) {
    return std::chrono::duration<double>(Clock::now()-from).count();
}

struct Settings {
    Path ct;
    Dims lo{}, size{};
    Vec spacing{1,1,1}; // XYZ micrometres
    Index window = 128, border = 16, batch = 4, readers = 4, tracers = 4;
    Index block = 256, halo = 16;
    std::string precision = "bf16", engine = "eager";
    int air = 0;
    bool source_check = true;
    // "ridge" links measured fibre centres. "qual" integrates paths with the pinned kernel.
    std::string tracer = "ridge";
    bool ridge = true;
    RidgeOptions links;
    // Distance between neighbouring sheets in micrometres, for the ridge consensus cut.
    RidgeConsensus consensus{.spacing = 105.6, .passes = 3};
    double kink_flank = 69.12, kink_degrees = 50.;
    Json tracing;
    // Arc lengths in micrometres of the same-fibre pairs that the ridge tracer writes.
    std::vector<double> pair_lags{250, 500, 1000, 2000};
    SheetLock lock;
    std::string precision_profile_sha256;
    std::string digest; // SHA-256 of the recipe as read
};

// Read each active option once and record exactly the values passed to the tracer.
Json tracing_profile(const Json& recipe, Settings& s) {
    Json::Object effective{{"schema", Json(std::string("tracing-v1"))}};
    const Json profile = recipe.has("tracing") ? recipe.at("tracing") : Json(effective);
    require(profile.at("schema").str() == "tracing-v1", "invalid tracing schema");
    const auto flag = [&](const char* name, bool& value) {
        if (profile.has(name)) value = profile.at(name).boolean();
        effective.emplace(name, Json(value));
    };
    const auto count = [&](const char* name, int& value, int maximum = 65536) {
        if (profile.has(name)) {
            const auto n = profile.at(name).size_value();
            require(n <= Index(maximum), std::string("invalid tracing count: ")+name);
            value = int(n);
        }
        effective.emplace(name, Json(Json::Number{std::to_string(value)}));
    };
    const auto real = [&](const char* name, double& value, double low = 0, double high = 1e6) {
        if (profile.has(name)) value = profile.at(name).number();
        require(value >= low && value <= high, std::string("invalid tracing value: ")+name);
        char text[64];
        const auto end = std::to_chars(text, text+sizeof text, value);
        effective.emplace(name, Json(Json::Number{std::string(text, end.ptr)}));
    };
    auto& o = s.lock;
    if (o.enabled) flag("consensus", o.consensus);
    if (s.ridge) {
        auto& l = s.links;
        real("thin", l.thin);
        real("reach", l.reach, 1e-6);
        real("lateral", l.lateral);
        real("off_plane", l.off_plane);
        real("slack", l.slack);
        real("turn_degrees", l.turn_degrees);
        real("normal_degrees", l.normal_degrees);
        flag("greedy", l.greedy);
        real("thin_lateral", l.thin_lateral);
        real("dedup", l.dedup);
        real("bridge_reach", l.bridge_reach);
        require(l.dedup == 0 || l.dedup >= 1e-6, "invalid dedup cell size");
        if (l.bridge_reach > 0) {
            require(l.bridge_reach >= 1e-6, "invalid bridge cell size");
            real("bridge_turn_degrees", l.bridge_turn_degrees);
            real("bridge_lateral", l.bridge_lateral);
            real("bridge_off_plane", l.bridge_off_plane);
            real("bridge_slack", l.bridge_slack);
            real("bridge_tail", l.bridge_tail);
            real("bridge_normal_degrees", l.bridge_normal_degrees);
            real("bridge_kink_degrees", l.bridge_kink_degrees);
        }
        real("min_length_um", o.min_length);
        real("kink_flank_um", s.kink_flank);
        real("kink_degrees", s.kink_degrees);
        std::vector<QualCurve> empty;
        ridge_chains({}, l);
        ridge_kink_cut(empty, s.kink_flank, s.kink_degrees);
        if (o.enabled && o.consensus) {
            auto& c = s.consensus;
            count("passes", c.passes, 64);
            if (c.passes) {
                real("radius", c.radius, 1e-6);
                real("window", c.window);
                real("step", c.step, 1e-6);
                real("threshold", c.threshold);
                real("sustain", c.sustain);
                real("cross_degrees", c.cross_degrees);
                count("min_common", c.min_common);
                real("drop", c.drop);
                real("cut_min_length_um", c.min_length);
                ridge_consensus_cut(empty, c);
            }
        }
    } else if (o.enabled) {
        real("slab_sigma", o.slab_sigma, 1e-6, 640);
        real("signed_sigma", o.signed_sigma, 1e-6, 640);
        real("agree_degrees", o.agree_degrees);
        real("slab_ratio", o.slab_ratio);
        real("cross_min", o.cross_min);
        real("family_weight", o.family_weight);
        count("normal_step", o.normal_step);
        real("off_plane_degrees", o.off_plane_degrees);
        real("drift_limit", o.drift_limit);
        count("drift_window", o.drift_window);
        count("drop", o.drop);
        count("min_points", o.min_points);
        flag("seed_normal", o.seed_normal);
        if (o.consensus) {
            real("radius_um", o.radius, 1e-6);
            real("layer_um", o.layer);
            real("shift_um", o.shift);
            real("drop_length_um", o.drop_length);
            real("sample_um", o.sample, .01);
            real("min_length_um", o.min_length);
            real("agreement", o.agreement);
            real("window_0_um", o.windows[0]);
            real("window_1_um", o.windows[1]);
            count("min_neighbours", o.min_neighbours);
        }
        sheet_neighbour_cut({}, {}, o);
    }
    for (const auto& [key, value] : profile.object())
        require(effective.contains(key), "unknown or inactive tracing option: "+key);
    return Json(std::move(effective));
}

Dims triple(const Json& j) {
    const auto& a = j.array();
    require(a.size() == 3, "expected three ZYX values");
    return {a[0].size_value(), a[1].size_value(), a[2].size_value()};
}

Settings parse(const Path& file, VolumeSource& ct_source) {
    const auto j = read_json(file);
    const auto digest = file_hash(file);
    for (const auto& [key, value] : j.object()) {
        (void)value;
        static constexpr std::string_view known[]{"schema","ct","spacing_xyz","window","border",
            "batch","precision","engine","air","readers","tracers","trace_block","trace_halo",
            "sheet_lock","source_check","tracer","pair_lags_um","sheet_spacing_um","tracing",
            "cache_dir","online","max_cache_bytes"};
        require(std::find(std::begin(known), std::end(known), key) != std::end(known),
                "unknown fibre stream key: " + key);
    }
    require(j.at("schema").str() == "sprezzatura-fibres-v1", "invalid fibre stream schema");
    Settings s;
    s.digest = digest;
    const auto& ct = j.at("ct");
    const auto base = fs::absolute(file).parent_path();
    const auto vol_defaults = parse_volume_defaults(j, base);
    ct_source = VolumeSource::open_required(j, "ct", base, vol_defaults,
                                            {.pin_local = false, .allow_crop_keys = true});
    s.ct = ct_source.path();
    const auto& extent = ct_source.shape();
    require(extent.size() == 3, "fibre stream needs rank-three ZYX CT");
    Dims hi{extent[0], extent[1], extent[2]};
    if (ct.is_object()) {
        if (ct.has("lo")) s.lo = triple(ct.at("lo"));
        if (ct.has("hi")) hi = triple(ct.at("hi"));
    }
    for (int d = 0; d < 3; ++d) {
        require(s.lo[d] < hi[d] && hi[d] <= extent[d], "CT selection outside source");
        s.size[d] = hi[d]-s.lo[d];
        require(s.size[d] >= 4 && s.size[d] <= (Index{1} << 24), "CT selection axis out of range");
    }
    const auto& pitch = j.at("spacing_xyz").array();
    require(pitch.size() == 3, "expected XYZ spacing");
    for (int d = 0; d < 3; ++d) {
        s.spacing[d] = pitch[d].number();
        require(std::isfinite(s.spacing[d]) && s.spacing[d] > 0, "invalid CT spacing");
    }
    const auto count = [&](const char* key, Index fallback, Index low, Index high) {
        if (!j.has(key)) return fallback;
        const auto n = j.at(key).size_value();
        require(n >= low && n <= high, std::string("fibre stream value out of range: ") + key);
        return n;
    };
    s.window = count("window", s.window, 64, 512);
    s.border = count("border", s.border, 0, 96);
    s.batch = count("batch", s.batch, 1, 64);
    // By default the decoders take a quarter of the threads and the tracers the rest.
    const Index threads = host::inspect().threads;
    s.readers = count("readers", std::clamp<Index>(threads/4, 1, 8), 1, 64);
    s.tracers = count("tracers", std::clamp<Index>(threads > s.readers ? threads-s.readers : 1, 1, 256),
                      1, 256);
    s.block = count("trace_block", s.block, 16, 512);
    s.halo = count("trace_halo", s.halo, 0, 128);
    s.air = int(count("air", 0, 0, 254));
    // The network has six halvings. Pooling by two needs an even border.
    require(s.window%64 == 0 && s.border%2 == 0 && 2*s.border < s.window,
            "window must be a multiple of 64 with an even border below half of it");
    // No block is wider than the nominal width.
    require(s.block+2*s.halo <= 640, "trace block with halo exceeds 640 cells");
    if (j.has("tracer")) s.tracer = j.at("tracer").str();
    require(s.tracer == "ridge" || s.tracer == "qual", "tracer must be ridge or qual");
    s.ridge = s.tracer == "ridge";
    if (s.ridge) {
        // The measuring filters read up to eight samples beyond a core. Their lengths are samples.
        require(s.border >= 8, "the ridge tracer needs a border of at least 8 samples");
        const auto [low, high] = std::minmax({s.spacing[0], s.spacing[1], s.spacing[2]});
        require(high <= 1.05*low, "the ridge tracer needs an isotropic sample pitch");
        // Links and bridges measured on Paris 4 and fitted within the 32-sample block halo (`bridge_reach + bridge_tail <= 32`). Lengths are samples.
        auto& l = s.links;
        l.greedy = true;
        l.reach = 3.5;
        l.lateral = .5;
        l.off_plane = .2;
        l.turn_degrees = 35;
        l.normal_degrees = 30;
        l.thin_lateral = 1.5;
        l.dedup = 1.8;
        l.bridge_reach = 24;
        l.bridge_turn_degrees = 45;
        l.bridge_lateral = .35;
        l.bridge_off_plane = .15;
        l.bridge_slack = 1.2;
        l.bridge_tail = 8;
        l.bridge_normal_degrees = 55;
        l.bridge_kink_degrees = 40;
        if (j.has("sheet_spacing_um")) {
            s.consensus.spacing = j.at("sheet_spacing_um").number();
            require(std::isfinite(s.consensus.spacing) && s.consensus.spacing >= 4*high && s.consensus.spacing <= 2000,
                    "sheet spacing must lie between four samples and 2 mm");
        }
        if (j.has("pair_lags_um")) {
            s.pair_lags.clear();
            for (const auto& lag : j.at("pair_lags_um").array()) {
                const double value = lag.number();
                require(std::isfinite(value) && value >= 2*high && value <= 1e5 &&
                        (s.pair_lags.empty() || value > s.pair_lags.back()),
                        "pair lags must rise from two samples to 100 mm");
                s.pair_lags.push_back(value);
            }
            require(s.pair_lags.size() <= 8, "at most eight pair lags");
        }
    } else {
        require(!j.has("pair_lags_um"), "pair lags need the ridge tracer");
        require(!j.has("sheet_spacing_um"), "the sheet spacing needs the ridge tracer");
        s.pair_lags.clear();
    }
    if (j.has("precision")) s.precision = j.at("precision").str();
    require(s.precision == "bf16" || s.precision == "fp32", "precision must be bf16 or fp32");
    if (j.has("engine")) s.engine = j.at("engine").str();
    require(s.engine == "eager" || s.engine == "compile", "engine must be eager or compile");
    s.lock.enabled = !j.has("sheet_lock") || j.at("sheet_lock").boolean();
    s.source_check = !j.has("source_check") || j.at("source_check").boolean();
    s.tracing = tracing_profile(j, s);
    return s;
}

template<class Body> void parallel(Index threads, Index count, Body&& body) {
    std::atomic<Index> next{0};
    std::exception_ptr error;
    std::mutex guard;
    const auto run = [&] {
        try {
            for (Index i = 0; (i = next.fetch_add(1)) < count;) body(i);
        } catch (...) {
            std::lock_guard lock(guard);
            if (!error) error = std::current_exception();
            next = count;
        }
    };
    std::vector<std::thread> pool;
    for (Index t = 1; t < std::min(threads, count); ++t) pool.emplace_back(run);
    run();
    for (auto& t : pool) t.join();
    if (error) std::rethrow_exception(error);
}

template<class T> using Channel = stream::Channel<T>;

// One worker per device loads the weights once. A private duplex socket at
// child fd 0 carries whole batches, so no window or map touches the disk.
class Worker : public stream::Worker {
    static std::vector<std::string> command(const Path& executable, const Path& checkpoint,
                                            const std::string& device, const Path& stage,
                                            const Settings& s) {
        std::vector<std::string> args{executable.string(), "fibre-unet", device, checkpoint.string(), stage.string(),
                "--stream", std::to_string(s.window), std::to_string(s.border),
                std::to_string(s.batch), s.precision, s.engine,
                s.ridge ? "nodes" : s.source_check ? "both" : "pooled"};
        if (!s.precision_profile_sha256.empty()) args.push_back(s.precision_profile_sha256);
        return args;
    }
public:
    const Path timing;
    Worker(const Path& executable, const Path& checkpoint, const std::string& device,
           const Path& stage, const Settings& s, std::function<bool()> interrupted, bool tune,
           const Path& profile, const std::string& checkpoint_sha256 = {})
        : stream::Worker(command(executable, checkpoint, device, stage, s), std::move(interrupted),
                         "presence worker", tune, profile, checkpoint_sha256),
          timing(stage/("timing-"+std::to_string(process_id())+".json")) {}
    void predict(const U8* windows, Index count, Index window_bytes, U8* cores, Index core_bytes) {
        request(count);
        transmit(windows, count*window_bytes);
        answered();
        receive(cores, count*core_bytes);
    }
    // Ridge nodes of both families for each window, at most `limit` per family.
    void measure(const U8* windows, Index count, Index window_bytes, Index limit,
                 std::vector<std::vector<RidgeNode>>& nodes) {
        request(count);
        transmit(windows, count*window_bytes);
        answered();
        nodes.assign(2*count, {});
        for (auto& list : nodes) {
            U8 size[4];
            receive(size, 4);
            const Index length = Index(size[0]) | Index(size[1]) << 8 | Index(size[2]) << 16 | Index(size[3]) << 24;
            fail(length <= limit, "returned too many nodes");
            list.resize(length);
            static_assert(sizeof(RidgeNode) == 40);
            if (length) receive(reinterpret_cast<U8*>(list.data()), length*sizeof(RidgeNode));
        }
    }
};

struct Job {
    Index layer, y, x;
    std::vector<U8> data;
};
struct Block {
    Index row;
    Dims lo, hi; // owned tracing cells
};
// One window core of both families at the source pitch. The bytes are a
// zlib stream, or the plain samples where `size` is the plain size.
struct Core {
    std::unique_ptr<U8[]> bytes;
    Index size = 0;
};
// One reply of a worker, waiting for its store thread.
struct Reply {
    std::vector<Job> batch;
    std::unique_ptr<U8[]> result;
    std::vector<std::vector<RidgeNode>> nodes; // ridge tracer: two lists per window
};
struct Layer {
    std::vector<U8> data; // two maps of depth*cells[1]*cells[2] bytes
    // With the source check: one core per predicted window.
    std::vector<Core> cores;
    // Ridge tracer: the nodes that each window owns, vertical then horizontal.
    std::vector<std::vector<RidgeNode>> nodes;
    Index depth = 0, pending = 0, users = 0;
    bool complete = false;
};
struct Row {
    Index first = 0, last = 0, remaining = 0; // inclusive layers
    bool queued = false;
    std::vector<Block> blocks;
};

// Even cuts. No block is wider than the nominal width or narrower than half of it.
std::vector<Index> cuts(Index cells, Index nominal) {
    const Index n = std::max<Index>(1, (cells+nominal-1)/nominal);
    std::vector<Index> out(n+1);
    for (Index i = 0; i <= n; ++i) out[i] = i*cells/n;
    return out;
}

// numpy.pad(mode="reflect"): mirror about the first and the last sample
// without repeating them, as often as the pad needs.
Index reflect(std::int64_t i, Index length) {
    if (length == 1) return 0;
    const auto period = 2*(std::int64_t(length)-1);
    auto m = i%period;
    if (m < 0) m += period;
    return Index(m >= std::int64_t(length) ? period-m : m);
}

struct Totals {
    std::array<std::uint64_t,2> fibres{}, points{};
    std::array<double,2> length{}; // micrometres
    std::uint64_t seeds = 0, no_normal = 0, off_plane = 0, drift = 0, consensus = 0, skipped = 0, kinks = 0;
    std::uint64_t blocks = 0, empty_blocks = 0;
    std::uint64_t joins = 0, open_ends = 0;
    std::array<std::uint64_t,8> pairs{};
};

// The points of one chain that one block owns. An open end has a link to a
// point of another block.
struct Fragment {
    int family = 0;
    std::vector<Vec> points; // physical XYZ
    std::vector<float> trust;
    std::vector<double> surv;
    std::vector<float> bridge_floor;
    std::vector<U8> bridged;
    bool open[2]{};
    Vec beyond[2]{};

    using Key = std::array<double,7>;
    // The link of one end, read from this side or from the other side.
    Key key(int end, bool reverse) const {
        const auto& in = end ? points.back() : points.front();
        const auto& a = reverse ? beyond[end] : in;
        const auto& b = reverse ? in : beyond[end];
        return {double(family), a[0], a[1], a[2], b[0], b[1], b[2]};
    }
    void turn() {
        std::reverse(points.begin(), points.end());
        std::reverse(trust.begin(), trust.end());
        std::reverse(surv.begin(), surv.end());
        std::reverse(bridge_floor.begin(), bridge_floor.end());
        std::reverse(bridged.begin(), bridged.end());
        std::swap(open[0], open[1]);
        std::swap(beyond[0], beyond[1]);
    }
};

class Stream {
    const Settings& s;
    const VolumeSource& ct;
    const RunOptions& options;
    const Index core, half;  // owned samples and cells per window axis
    Dims cells{}, windows{};
    // First core sample of each window. Cores start every `core` samples.
    // The last window moves back so that its core ends with the last cell,
    // as the villa tile lattice does. Window i owns samples
    // [core*i, core*(i+1)) below the end of the cells.
    std::array<std::vector<Index>,3> origin;
    Index plane;             // samples in one CT plane
    std::vector<Layer> layers;
    std::vector<Row> rows;
    std::mutex state;
    std::condition_variable room;
    Index live = 0, cap = 0, queued_rows = 0;
    Channel<Job> jobs;
    Channel<Reply> replies;
    Channel<Block> blocks;
    std::atomic<Index> feeding{0};
    std::atomic<std::uint64_t> plain_bytes{0}, held_bytes{0}, node_count{0};
    std::atomic<bool> failed{false};
    std::exception_ptr error;
    std::mutex error_guard, output_guard, join_guard;
    std::ofstream output, pair_output;
    // Fragments that wait for the block beyond an open end, by the link of that end.
    std::map<Fragment::Key, std::shared_ptr<Fragment>> pending;
    Totals totals;
    std::atomic<std::uint64_t> air{0}, predicted{0};
    std::atomic<std::uint64_t> read_ns{0}, predict_ns{0}, trace_ns{0};

    bool stopped() const { return failed || (options.stop && options.stop()); }

    void fail() {
        {
            std::lock_guard lock(error_guard);
            if (!error) error = std::current_exception();
        }
        failed = true;
        jobs.abort();
        replies.abort();
        blocks.abort();
        std::lock_guard lock(state);
        room.notify_all();
    }

    std::int64_t slab_base(Index layer) const {
        return std::int64_t(origin[0][layer]) - std::int64_t(s.border);
    }
    // Planes that the slab of this layer shares with the slab before it.
    Index carried(Index layer) const {
        return layer ? s.window-(origin[0][layer]-origin[0][layer-1]) : 0;
    }

    // Plane k of a slab holds z = base + k. Read the planes inside the
    // selection that the previous slab did not hold.
    void read_planes(std::vector<U8>& slab, Index layer) {
        const auto start = Clock::now();
        const auto base = slab_base(layer);
        const std::int64_t za = std::max<std::int64_t>(0, base+std::int64_t(carried(layer)));
        const std::int64_t zb = std::min<std::int64_t>(std::int64_t(s.size[0])-1, base+std::int64_t(s.window)-1);
        if (za <= zb) {
            if (ct.is_remote()) {
                ct.ensure_crop({s.lo[0]+Index(za), s.lo[1], s.lo[2]},
                               {s.lo[0]+Index(zb)+1, s.lo[1]+s.size[1], s.lo[2]+s.size[2]});
            }
            // One task per chunk column decodes every chunk once.
            const auto& chunk = ct.chunks();
            const Index step_y = chunk.empty() ? 256 : chunk[1];
            const Index step_x = chunk.empty() ? s.size[2] : chunk[2];
            struct Tile { Index y0, y1, x0, x1; };
            std::vector<Tile> tiles;
            const auto edge = [](Index offset, Index step, Index at) { return (offset+at)/step*step; };
            for (Index y = 0; y < s.size[1];) {
                const Index y1 = std::min(s.size[1], edge(s.lo[1], step_y, y)+step_y-s.lo[1]);
                for (Index x = 0; x < s.size[2];) {
                    const Index x1 = std::min(s.size[2], edge(s.lo[2], step_x, x)+step_x-s.lo[2]);
                    tiles.push_back({y, y1, x, x1});
                    x = x1;
                }
                y = y1;
            }
            const Index depth = Index(zb-za+1);
            parallel(s.readers, tiles.size(), [&](Index i) {
                if (stopped()) throw std::runtime_error("fibre stream interrupted");
                const auto t = tiles[i];
                const Index h = t.y1-t.y0, w = t.x1-t.x0;
                std::vector<U8> box(depth*h*w);
                ct.bytes({s.lo[0]+Index(za), s.lo[1]+t.y0, s.lo[2]+t.x0},
                         {s.lo[0]+Index(zb)+1, s.lo[1]+t.y1, s.lo[2]+t.x1}, box.data());
                for (Index z = 0; z < depth; ++z) {
                    auto* target = slab.data() + Index(za-base+std::int64_t(z))*plane;
                    for (Index y = 0; y < h; ++y)
                        std::memcpy(target + (t.y0+y)*s.size[2] + t.x0, box.data() + (z*h+y)*w, w);
                }
            });
        }
        read_ns += std::uint64_t(seconds(start)*1e9);
    }

    // Carry the shared planes from the previous slab, then reflect the planes
    // that lie outside the selection.
    void close_slab(std::vector<U8>& slab, const std::vector<U8>* previous, Index layer) {
        const auto base = slab_base(layer);
        if (const Index shared = carried(layer))
            std::memcpy(slab.data(), previous->data()+(s.window-shared)*plane, shared*plane);
        for (std::int64_t k = 0; k < std::int64_t(s.window); ++k) {
            const std::int64_t z = base+k;
            if (z >= 0 && z < std::int64_t(s.size[0])) continue;
            const auto source = std::int64_t(reflect(z, s.size[0]))-base;
            require(source >= 0 && source < std::int64_t(s.window), "reflected plane outside its slab");
            std::memcpy(slab.data()+Index(k)*plane, slab.data()+Index(source)*plane, plane);
        }
    }

    bool extract(const std::vector<U8>& slab, Index wy, Index wx, std::vector<U8>& out) const {
        const Index n = s.window;
        out.resize(n*n*n);
        const auto y0 = std::int64_t(origin[1][wy])-std::int64_t(s.border);
        const auto x0 = std::int64_t(origin[2][wx])-std::int64_t(s.border);
        const auto nx = std::int64_t(s.size[2]);
        // The samples inside the selection form one run. Reflect the others.
        const std::int64_t left = std::clamp<std::int64_t>(-x0, 0, std::int64_t(n));
        const std::int64_t stop = std::clamp<std::int64_t>(nx-x0, left, std::int64_t(n));
        std::vector<Index> column(n);
        for (Index x = 0; x < n; ++x) column[x] = reflect(x0+std::int64_t(x), s.size[2]);
        U8 peak = 0;
        for (Index z = 0; z < n; ++z)
            for (Index y = 0; y < n; ++y) {
                const U8* row = slab.data() + z*plane + reflect(y0+std::int64_t(y), s.size[1])*s.size[2];
                U8* target = out.data() + (z*n+y)*n;
                if (stop > left) std::memcpy(target+left, row+(x0+left), Index(stop-left));
                for (Index x = 0; x < Index(left); ++x) target[x] = row[column[x]];
                for (Index x = Index(stop); x < n; ++x) target[x] = row[column[x]];
                if (peak <= s.air) peak = std::max(peak, *std::max_element(target, target+n));
            }
        return peak > s.air;
    }

    void window_done(Index layer) {
        std::unique_lock lock(state);
        auto& l = layers[layer];
        if (--l.pending) return;
        l.complete = true;
        schedule(lock);
    }

    // Caller holds the state lock. A row starts once its layers are complete.
    void schedule(std::unique_lock<std::mutex>&) {
        for (Index r = 0; r < rows.size(); ++r) {
            auto& row = rows[r];
            if (row.queued) continue;
            bool ready = true;
            for (Index l = row.first; ready && l <= row.last; ++l) ready = layers[l].complete;
            if (!ready) continue;
            row.queued = true;
            row.remaining = row.blocks.size();
            ++queued_rows;
            for (const auto& b : row.blocks) blocks.push(b);
        }
        if (queued_rows == rows.size()) blocks.close();
    }

    Index core_bytes() const { return 2*core*core*core; }
    Index pooled_bytes() const { return 2*half*half*half; }

    Index reply_bytes() const { return (s.source_check ? core_bytes() : 0) + pooled_bytes(); }

    // The feed thread only moves batches to and from its device. A store
    // thread keeps the replies, so the device does not wait for that work.
    void feed(Worker& worker) {
        const Index window_bytes = s.window*s.window*s.window, reply = reply_bytes();
        std::vector<Job> batch;
        std::vector<U8> input(s.batch*window_bytes);
        for (;;) {
            batch.clear();
            if (!jobs.pop(batch, s.batch)) return;
            for (Index i = 0; i < batch.size(); ++i) {
                std::memcpy(input.data()+i*window_bytes, batch[i].data.data(), window_bytes);
                std::vector<U8>().swap(batch[i].data);
            }
            Reply answer;
            const auto start = Clock::now();
            if (s.ridge) worker.measure(input.data(), batch.size(), window_bytes, window_bytes, answer.nodes);
            else {
                answer.result = std::make_unique_for_overwrite<U8[]>(batch.size()*reply);
                worker.predict(input.data(), batch.size(), window_bytes, answer.result.get(), reply);
            }
            predict_ns += std::uint64_t(seconds(start)*1e9);
            answer.batch = std::move(batch);
            replies.push(std::move(answer));
        }
    }

    // Unpooled probabilities are mostly runs of one value. A run-length
    // deflate stream holds them in a fraction of their size.
    Core pack(const U8* samples, z_stream& stream, std::vector<U8>& scratch) {
        const Index plain = core_bytes();
        Core out;
        require(deflateReset(&stream) == Z_OK, "cannot reset deflater");
        stream.next_in = const_cast<Bytef*>(samples);
        stream.avail_in = uInt(plain);
        stream.next_out = scratch.data();
        stream.avail_out = uInt(scratch.size());
        const bool smaller = deflate(&stream, Z_FINISH) == Z_STREAM_END && stream.total_out < plain;
        out.size = smaller ? Index(stream.total_out) : plain;
        out.bytes = std::make_unique_for_overwrite<U8[]>(out.size);
        std::memcpy(out.bytes.get(), smaller ? scratch.data() : samples, out.size);
        plain_bytes += plain;
        held_bytes += out.size;
        return out;
    }

    void unpack(const Core& packed, U8* samples) const {
        const Index plain = core_bytes();
        if (packed.size == plain) {
            std::memcpy(samples, packed.bytes.get(), plain);
            return;
        }
        uLongf size = uLongf(plain);
        require(uncompress(samples, &size, packed.bytes.get(), uLong(packed.size)) == Z_OK && size == plain,
                "invalid packed core");
    }

    // Samples [first, last) of one axis that window w owns.
    std::array<Index,2> owned_samples(int d, Index w) const {
        return {core*w, w+1 < windows[d] ? core*(w+1) : std::min(2*cells[d], s.size[d])};
    }

    // Move the nodes of one window to selection samples. Keep those in the samples it owns.
    void keep(const Job& job, std::vector<RidgeNode>& vertical, std::vector<RidgeNode>& horizontal) {
        const Index at[3]{job.layer, job.y, job.x};
        double shift[3], low[3], high[3];
        for (int d = 0; d < 3; ++d) { // XYZ
            const int a = 2-d;
            shift[d] = double(origin[a][at[a]])-double(s.border);
            const auto range = owned_samples(a, at[a]);
            low[d] = double(range[0])-.5;
            high[d] = double(range[1])-.5;
        }
        auto& slot = layers[job.layer].nodes;
        std::uint64_t kept = 0;
        for (int f = 0; f < 2; ++f) {
            auto& list = f ? horizontal : vertical;
            std::vector<RidgeNode> mine;
            for (auto node : list) {
                bool inside = true;
                for (int d = 0; d < 3; ++d) {
                    require(std::isfinite(node.position[d]) && node.position[d] >= -1 &&
                            node.position[d] <= float(s.window) && std::isfinite(node.direction[d]) &&
                            std::isfinite(node.normal[d]), "presence worker returned an invalid node");
                    const double g = shift[d]+double(node.position[d]);
                    inside = inside && g >= low[d] && g < high[d];
                    node.position[d] = float(g);
                }
                require(std::isfinite(node.strength), "presence worker returned an invalid node");
                if (inside) mine.push_back(node);
            }
            kept += mine.size();
            slot[2*(job.y*windows[2]+job.x)+f] = std::move(mine);
        }
        node_count += kept;
    }

    // Trace one block from the nodes of its cells and its halo.
    void ridge_block(const Block& b, const Dims& lo, const Dims& size, Totals& local,
                     std::vector<Fragment>& fragments) {
        double low[3], high[3];
        Index first[3], last[3];
        for (int a = 0; a < 3; ++a) { // ZYX
            low[2-a] = 2.*double(lo[a])-.5;
            high[2-a] = 2.*double(lo[a]+size[a])-.5;
            first[a] = std::min(2*lo[a]/core, windows[a]-1);
            last[a] = std::min((2*(lo[a]+size[a])-1)/core, windows[a]-1);
        }
        std::array<std::vector<RidgeNode>,2> nodes;
        for (Index wz = first[0]; wz <= last[0]; ++wz)
            for (Index wy = first[1]; wy <= last[1]; ++wy)
                for (Index wx = first[2]; wx <= last[2]; ++wx)
                    for (int f = 0; f < 2; ++f)
                        for (const auto& node : layers[wz].nodes[2*(wy*windows[2]+wx)+f]) {
                            bool inside = true;
                            for (int d = 0; d < 3; ++d)
                                inside = inside && node.position[d] >= low[d] && node.position[d] < high[d];
                            if (inside) nodes[f].push_back(node);
                        }
        local.seeds = nodes[0].size()+nodes[1].size();
        if (!local.seeds) {
            ++local.empty_blocks;
            return;
        }
        // Physical coordinates of the source, as the Qual curves have them.
        const auto physical_pos = [&](const double p[3]) {
            Vec q{};
            for (int d = 0; d < 3; ++d) q[std::size_t(d)] = (p[d] + double(s.lo[2 - d])) * s.spacing[std::size_t(d)];
            return q;
        };
        const auto physical = [&](const RidgeNode& node) {
            const double p[3]{double(node.position[0]), double(node.position[1]), double(node.position[2])};
            return physical_pos(p);
        };
        std::vector<QualCurve> curves;
        // A bridge and an observed node can coincide even within one family.
        std::vector<std::size_t> offsets;
        struct PointTrust {
            float confidence;
            double survival;
            float bridge_min;
            U8 bridged;
        };
        std::vector<PointTrust> points;
        std::vector<std::vector<float>> trust;
        const double cos_lim = std::cos(35.0 * 3.14159265358979323846 / 180.0);
        const double sin_lim = std::sqrt(1.0 - cos_lim * cos_lim);
        for (int f = 0; f < 2; ++f) {
            std::vector<detail::RidgeBridge> bridges;
            const auto chains = detail::ridge_chains(nodes[f], s.links, &trust, &bridges);
            for (std::size_t c = 0; c < chains.size(); ++c) {
                const auto& chain = chains[c];
                offsets.push_back(points.size());
                QualCurve curve;
                curve.family = f;
                for (std::size_t k = 0; k < chain.size(); ++k) {
                    const auto i = chain[k];
                    if (k > 0) {
                        const RidgeNode& prev_n = nodes[f][chain[k - 1]];
                        const RidgeNode& cur_n = nodes[f][i];
                        double d[3]{};
                        for (int dim = 0; dim < 3; ++dim)
                            d[dim] = double(cur_n.position[dim]) - double(prev_n.position[dim]);
                        const double gap = std::hypot(d[0], d[1], d[2]);
                        if (bridges[i].other == chain[k-1]) {
                            const auto dir_fallback = [&](const float* raw_t) {
                                std::array<double, 3> out{double(raw_t[0]), double(raw_t[1]), double(raw_t[2])};
                                const double norm = std::hypot(out[0], out[1], out[2]);
                                if (norm > 1e-9) {
                                    for (double& v : out) v /= norm;
                                } else {
                                    out = {d[0] / gap, d[1] / gap, d[2] / gap};
                                }
                                if (out[0] * d[0] + out[1] * d[1] + out[2] * d[2] < 0.0)
                                    for (double& v : out) v = -v;
                                return out;
                            };
                            std::size_t idx_back = k - 1;
                            double arc_back = 0.0;
                            while (idx_back > 0 && arc_back < s.links.bridge_tail) {
                                const RidgeNode& p0 = nodes[f][chain[idx_back - 1]];
                                const RidgeNode& p1 = nodes[f][chain[idx_back]];
                                const double step_d = std::hypot(double(p1.position[0]) - double(p0.position[0]),
                                                                 double(p1.position[1]) - double(p0.position[1]),
                                                                 double(p1.position[2]) - double(p0.position[2]));
                                if (bridges[chain[idx_back]].other == chain[idx_back-1]) break;
                                arc_back += step_d;
                                --idx_back;
                            }
                            const RidgeNode& tail_back = nodes[f][chain[idx_back]];
                            double v_prev[3]{double(prev_n.position[0]) - double(tail_back.position[0]),
                                             double(prev_n.position[1]) - double(tail_back.position[1]),
                                             double(prev_n.position[2]) - double(tail_back.position[2])};
                            double l_prev = std::hypot(v_prev[0], v_prev[1], v_prev[2]);
                            std::array<double, 3> u_prev{};
                            if (l_prev > 1e-6) {
                                u_prev = {v_prev[0] / l_prev, v_prev[1] / l_prev, v_prev[2] / l_prev};
                            } else {
                                l_prev = 0.0;
                                u_prev = dir_fallback(prev_n.direction);
                            }

                            std::size_t idx_fwd = k;
                            double arc_fwd = 0.0;
                            while (idx_fwd + 1 < chain.size() && arc_fwd < s.links.bridge_tail) {
                                const RidgeNode& p0 = nodes[f][chain[idx_fwd]];
                                const RidgeNode& p1 = nodes[f][chain[idx_fwd + 1]];
                                const double step_d = std::hypot(double(p1.position[0]) - double(p0.position[0]),
                                                                 double(p1.position[1]) - double(p0.position[1]),
                                                                 double(p1.position[2]) - double(p0.position[2]));
                                if (bridges[chain[idx_fwd]].other == chain[idx_fwd+1]) break;
                                arc_fwd += step_d;
                                ++idx_fwd;
                            }
                            const RidgeNode& tail_fwd = nodes[f][chain[idx_fwd]];
                            double v_cur[3]{double(tail_fwd.position[0]) - double(cur_n.position[0]),
                                            double(tail_fwd.position[1]) - double(cur_n.position[1]),
                                            double(tail_fwd.position[2]) - double(cur_n.position[2])};
                            double l_cur = std::hypot(v_cur[0], v_cur[1], v_cur[2]);
                            std::array<double, 3> u_cur{};
                            if (l_cur > 1e-6) {
                                u_cur = {v_cur[0] / l_cur, v_cur[1] / l_cur, v_cur[2] / l_cur};
                            } else {
                                l_cur = 0.0;
                                u_cur = dir_fallback(cur_n.direction);
                            }

                            const bool swap_end = std::lexicographical_compare(
                                cur_n.position, cur_n.position + 3, prev_n.position, prev_n.position + 3);
                            const RidgeNode& a = swap_end ? cur_n : prev_n;
                            const RidgeNode& b = swap_end ? prev_n : cur_n;
                            double chord[3]{};
                            for (int dim = 0; dim < 3; ++dim)
                                chord[dim] = (double(b.position[dim]) - double(a.position[dim])) / gap;
                            const std::array<double, 3> u_a = swap_end ? std::array<double, 3>{-u_cur[0], -u_cur[1], -u_cur[2]} : u_prev;
                            const std::array<double, 3> u_b = swap_end ? std::array<double, 3>{-u_prev[0], -u_prev[1], -u_prev[2]} : u_cur;
                            const double l_a = swap_end ? l_cur : l_prev;
                            const double l_b = swap_end ? l_prev : l_cur;
                            const auto align_tan = [&](const std::array<double, 3>& raw_t) {
                                std::array<double, 3> dir = raw_t;
                                const double norm = std::hypot(dir[0], dir[1], dir[2]);
                                if (!(norm > 1e-9)) return std::array<double, 3>{chord[0], chord[1], chord[2]};
                                for (double& v : dir) v /= norm;
                                double dot_c = dir[0] * chord[0] + dir[1] * chord[1] + dir[2] * chord[2];
                                if (dot_c < 0.0) {
                                    for (double& v : dir) v = -v;
                                    dot_c = -dot_c;
                                }
                                if (dot_c < cos_lim) {
                                    double perp[3]{};
                                    double pn = 0.0;
                                    for (int dim = 0; dim < 3; ++dim) {
                                        perp[dim] = dir[std::size_t(dim)] - dot_c * chord[dim];
                                        pn += perp[dim] * perp[dim];
                                    }
                                    pn = std::sqrt(pn);
                                    if (pn > 1e-9) {
                                        for (int dim = 0; dim < 3; ++dim)
                                            dir[std::size_t(dim)] = cos_lim * chord[dim] + sin_lim * (perp[dim] / pn);
                                    } else {
                                        dir = {chord[0], chord[1], chord[2]};
                                    }
                                }
                                return dir;
                            };
                            const std::array<double, 3> raw_ta{
                                gap * u_a[0] + l_a * chord[0],
                                gap * u_a[1] + l_a * chord[1],
                                gap * u_a[2] + l_a * chord[2],
                            };
                            const std::array<double, 3> raw_tb{
                                gap * u_b[0] + l_b * chord[0],
                                gap * u_b[1] + l_b * chord[1],
                                gap * u_b[2] + l_b * chord[2],
                            };
                            const auto ta = align_tan(raw_ta);
                            const auto tb = align_tan(raw_tb);
                            const int steps = std::max(2, int(std::ceil(gap / 2.0)));
                            const float bridge_w = bridges[i].confidence;
                            const float clamped_bw = std::clamp(bridge_w, 0.0f, 1.0f);
                            const double step_surv = std::pow(double(clamped_bw), 1.0 / double(steps - 1));
                            std::vector<Vec> mid;
                            mid.reserve(std::size_t(steps - 1));
                            for (int st = 1; st < steps; ++st) {
                                const double u = double(st) / double(steps);
                                const double u2 = u * u, u3 = u2 * u;
                                const double h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
                                const double h10 = u3 - 2.0 * u2 + u;
                                const double h01 = -2.0 * u3 + 3.0 * u2;
                                const double h11 = u3 - u2;
                                const double p_samp[3]{
                                    h00 * double(a.position[0]) + h10 * gap * ta[0] + h01 * double(b.position[0]) +
                                        h11 * gap * tb[0],
                                    h00 * double(a.position[1]) + h10 * gap * ta[1] + h01 * double(b.position[1]) +
                                        h11 * gap * tb[1],
                                    h00 * double(a.position[2]) + h10 * gap * ta[2] + h01 * double(b.position[2]) +
                                        h11 * gap * tb[2],
                                };
                                mid.push_back(physical_pos(p_samp));
                            }
                            if (swap_end) std::reverse(mid.begin(), mid.end());
                            for (const Vec& mp : mid) {
                                curve.points.push_back(mp);
                                points.push_back({bridge_w, step_surv, clamped_bw, 1});
                            }
                        }
                    }
                    const Vec pt = physical(nodes[f][i]);
                    curve.points.push_back(pt);
                    points.push_back({trust[c][k], 1.0, 1.0f, 0});
                }
                if (curve.points.size() >= 2) curves.push_back(std::move(curve));
            }
        }
        local.kinks = detail::ridge_kink_cut(curves, s.kink_flank, s.kink_degrees, 0, offsets);
        if (s.lock.enabled && s.lock.consensus && !curves.empty())
            local.consensus = detail::ridge_consensus_cut(curves, s.consensus, offsets);
        // Each run of owned points is a fragment. A link to a point of another block opens its end.
        for (std::size_t c = 0; c < curves.size(); ++c) {
            const auto& curve = curves[c];
            const auto count = curve.points.size();
            for (Index i = 0; i < count;) {
                if (!owned(b, curve.points[i])) {
                    ++i;
                    continue;
                }
                Fragment fragment;
                fragment.family = curve.family != 0;
                if (i) {
                    fragment.open[0] = true;
                    fragment.beyond[0] = curve.points[i-1];
                }
                for (; i < count && owned(b, curve.points[i]); ++i) {
                    fragment.points.push_back(curve.points[i]);
                    const auto& point = points.at(offsets.at(c)+i);
                    fragment.trust.push_back(point.confidence);
                    fragment.surv.push_back(point.survival);
                    fragment.bridge_floor.push_back(point.bridge_min);
                    fragment.bridged.push_back(point.bridged);
                }
                if (i < count) {
                    fragment.open[1] = true;
                    fragment.beyond[1] = curve.points[i];
                }
                if (fragment.points.size() > 1 || fragment.open[0] || fragment.open[1])
                    fragments.push_back(std::move(fragment));
            }
        }
    }

    // Every point belongs to the block that owns its tracing cell.
    bool owned(const Block& b, const Vec& q) const {
        for (int d = 0; d < 3; ++d) {
            const double native = q[d]/s.spacing[d] - double(s.lo[2-d]);
            const auto cell = Index(std::clamp(std::floor((native+.5)/2), 0., double(cells[2-d]-1)));
            if (cell < b.lo[2-d] || cell >= b.hi[2-d]) return false;
        }
        return true;
    }

    // Write one whole fibre and its same-fibre pairs.
    void publish(Fragment& f, Totals& local, std::string& bytes, std::string& pairs) const {
        const auto count = f.points.size();
        if (count < 2) return;
        double total_length = 0.0;
        for (Index i = 1; i < count; ++i) {
            const auto& p = f.points[i - 1];
            const auto& q = f.points[i];
            total_length += std::hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]);
        }
        if (!(total_length >= s.lock.min_length)) return;
        if (f.points.back() < f.points.front()) f.turn();
        const std::uint32_t n = std::uint32_t(count);
        bytes.push_back(char(f.family));
        bytes.append(reinterpret_cast<const char*>(&n), 4);
        std::vector<double> arc(count, 0);
        std::vector<float> xyz(3*count);
        for (Index i = 0; i < count; ++i) {
            for (int d = 0; d < 3; ++d) xyz[3*i+d] = float(f.points[i][d]/s.spacing[d]);
            if (i) {
                const auto& p = f.points[i-1];
                const auto& q = f.points[i];
                arc[i] = arc[i-1]+std::hypot(q[0]-p[0], q[1]-p[1], q[2]-p[2]);
            }
        }
        bytes.append(reinterpret_cast<const char*>(xyz.data()), 12*count);
        ++local.fibres[f.family];
        local.points[f.family] += n;
        local.length[f.family] += arc.back();
        // Pairs of one lag do not overlap. The weight is the least point confidence,
        // scaled by cumulative multiplicative survival across any serial bridges.
        for (Index k = 0; k < s.pair_lags.size(); ++k) {
            const double lag = s.pair_lags[k];
            if (arc.back() < lag) break;
            Index a = 0;
            float min_trust = f.trust[0];
            double prod_surv = 1.0;
            double min_bridge = 1.0;
            Index bridges = f.bridged[0] ? 1 : 0;
            for (Index i = 1; i < count; ++i) {
                min_trust = std::min(min_trust, f.trust[i]);
                prod_surv *= f.surv[i];
                if (f.bridged[i]) {
                    if (!f.bridged[i - 1]) ++bridges;
                    min_bridge = std::min(min_bridge, double(f.bridge_floor[i]));
                }
                if (arc[i]-arc[a] < lag) continue;
                float weight = min_trust;
                if (bridges >= 2 && min_bridge < 1.0) {
                    const double ratio = min_bridge > 0.0 ? std::min(1.0, prod_surv / min_bridge) : 0.0;
                    weight = float(std::clamp(double(min_trust) * ratio, 0.0, 1.0));
                }
                const std::uint32_t tag = std::uint32_t(f.family) | std::uint32_t(k) << 8;
                pairs.append(reinterpret_cast<const char*>(&xyz[3*a]), 12);
                pairs.append(reinterpret_cast<const char*>(&xyz[3*i]), 12);
                pairs.append(reinterpret_cast<const char*>(&weight), 4);
                pairs.append(reinterpret_cast<const char*>(&tag), 4);
                ++local.pairs[k];
                a = i;
                min_trust = f.trust[i];
                prod_surv = 1.0;
                min_bridge = 1.0;
                bridges = f.bridged[i] ? 1 : 0;
            }
        }
    }

    // Join the fragments of a block with the waiting fragments of other blocks.
    void join(std::vector<Fragment>& fresh, Totals& local, std::string& bytes, std::string& pairs) {
        std::vector<Fragment> closed;
        {
            std::lock_guard lock(join_guard);
            for (auto& f : fresh) {
                for (bool merged = true; merged;) {
                    merged = false;
                    for (int end = 0; end < 2 && !merged; ++end) {
                        if (!f.open[end]) continue;
                        const auto wanted = f.key(end, true);
                        const auto found = pending.find(wanted);
                        if (found == pending.end()) continue;
                        const auto other = found->second;
                        int side = 0;
                        for (int e = 0; e < 2; ++e)
                            if (other->open[e]) {
                                const auto key = other->key(e, false);
                                if (key == wanted) side = e;
                                pending.erase(key);
                            }
                        if (end == 0) f.turn();
                        if (side == 1) other->turn();
                        f.points.insert(f.points.end(), other->points.begin(), other->points.end());
                        f.trust.insert(f.trust.end(), other->trust.begin(), other->trust.end());
                        f.surv.insert(f.surv.end(), other->surv.begin(), other->surv.end());
                        f.bridge_floor.insert(f.bridge_floor.end(), other->bridge_floor.begin(), other->bridge_floor.end());
                        f.bridged.insert(f.bridged.end(), other->bridged.begin(), other->bridged.end());
                        f.open[1] = other->open[1];
                        f.beyond[1] = other->beyond[1];
                        ++local.joins;
                        merged = true;
                    }
                }
                if (f.open[0] || f.open[1]) {
                    const auto held = std::make_shared<Fragment>(std::move(f));
                    for (int e = 0; e < 2; ++e)
                        if (held->open[e]) pending[held->key(e, false)] = held;
                } else closed.push_back(std::move(f));
            }
        }
        for (auto& f : closed) publish(f, local, bytes, pairs);
    }

    void store() {
        const Index reply = reply_bytes();
        z_stream stream{};
        std::vector<U8> scratch;
        const bool pack_cores = !s.ridge && s.source_check;
        if (pack_cores) {
            require(deflateInit2(&stream, 1, Z_DEFLATED, MAX_WBITS, 8, Z_RLE) == Z_OK, "cannot initialize deflater");
            scratch.resize(core_bytes());
        }
        struct End {
            z_stream* stream = nullptr;
            bool live = false;
            End(z_stream* s_in, bool is_live) : stream(s_in), live(is_live) {}
            End(const End&) = delete;
            End& operator=(const End&) = delete;
            End(End&&) = delete;
            End& operator=(End&&) = delete;
            ~End() { if (live) deflateEnd(stream); }
        } end{&stream, pack_cores};
        std::vector<Reply> one;
        for (;;) {
            one.clear();
            if (!replies.pop(one, 1)) return;
            const auto& batch = one[0].batch;
            for (Index i = 0; i < batch.size(); ++i) {
                const auto& job = batch[i];
                auto& layer = layers[job.layer];
                if (s.ridge) {
                    keep(job, one[0].nodes[2*i], one[0].nodes[2*i+1]);
                    ++predicted;
                    window_done(job.layer);
                    continue;
                }
                const U8* answer = one[0].result.get() + i*reply;
                if (s.source_check) {
                    // Each window has its own slot. Blocks read it after the layer completes.
                    layer.cores[job.y*windows[2]+job.x] = pack(answer, stream, scratch);
                    answer += core_bytes();
                }
                // Copy the cells that this window owns.
                const Index at[3]{job.layer, job.y, job.x};
                Index first[3], last[3], skip[3];
                for (int d = 0; d < 3; ++d) {
                    first[d] = half*at[d];
                    last[d] = std::min(half*(at[d]+1), cells[d]);
                    skip[d] = first[d]-origin[d][at[d]]/2;
                }
                const Index area = cells[1]*cells[2], width = last[2]-first[2];
                for (Index c = 0; c < 2; ++c)
                    for (Index z = first[0]; z < last[0]; ++z)
                        for (Index y = first[1]; y < last[1]; ++y)
                            std::memcpy(layer.data.data() + (c*layer.depth+(z-first[0]))*area + y*cells[2] + first[2],
                                        answer + ((c*half+skip[0]+(z-first[0]))*half + skip[1]+(y-first[1]))*half + skip[2],
                                        width);
                ++predicted;
                window_done(job.layer);
            }
        }
    }

    // The uint8 probabilities at the source pitch for a box of cells.
    void source_box(const Dims& lo, const Dims& size, std::vector<U8>& out) const {
        const Dims n{2*size[0], 2*size[1], 2*size[2]};
        const Index count = n[0]*n[1]*n[2], face = core*core;
        out.assign(2*count, 0);
        // Window w owns the samples [from(w), to(w)) of its axis.
        const auto window = [&](int d, Index sample) { return std::min(sample/core, windows[d]-1); };
        const auto from = [&](int d, Index w) { return std::max(core*w, 2*lo[d]); };
        const auto to = [&](int d, Index w) {
            return std::min(w+1 < windows[d] ? core*(w+1) : 2*cells[d], 2*lo[d]+n[d]);
        };
        std::vector<U8> plain(core_bytes());
        for (Index wz = window(0, 2*lo[0]); wz <= window(0, 2*lo[0]+n[0]-1); ++wz)
            for (Index wy = window(1, 2*lo[1]); wy <= window(1, 2*lo[1]+n[1]-1); ++wy)
                for (Index wx = window(2, 2*lo[2]); wx <= window(2, 2*lo[2]+n[2]-1); ++wx) {
                    const auto& packed = layers[wz].cores[wy*windows[2]+wx];
                    if (!packed.bytes) continue; // an air window
                    unpack(packed, plain.data());
                    const Index x0 = from(2, wx), run = to(2, wx)-x0;
                    for (Index c = 0; c < 2; ++c)
                        for (Index z = from(0, wz); z < to(0, wz); ++z)
                            for (Index y = from(1, wy); y < to(1, wy); ++y)
                                std::memcpy(out.data() + c*count + ((z-2*lo[0])*n[1] + (y-2*lo[1]))*n[2] + (x0-2*lo[2]),
                                            plain.data() + c*core*face + (z-origin[0][wz])*face +
                                                (y-origin[1][wy])*core + (x0-origin[2][wx]), run);
                }
    }

    // Write the stretches of each curve that lie in the cells of the block.
    void write_curves(const Block& b, const std::vector<QualCurve>& curves, Totals& local, std::string& bytes) const {
        // Every point belongs to the block that owns its tracing cell.
        const auto owned = [&](const Vec& q) {
            for (int d = 0; d < 3; ++d) {
                const double native = q[d]/s.spacing[d] - double(s.lo[2-d]);
                const auto cell = Index(std::clamp(std::floor((native+.5)/2), 0.,
                                                   double(cells[2-d]-1)));
                if (cell < b.lo[2-d] || cell >= b.hi[2-d]) return false;
            }
            return true;
        };
        const auto emit = [&](const QualCurve& curve, Index first, Index last) {
            if (last-first < 2) return;
            const auto family = Index(curve.family != 0);
            const std::uint32_t n = std::uint32_t(last-first);
            bytes.push_back(char(family));
            bytes.append(reinterpret_cast<const char*>(&n), 4);
            for (Index i = first; i < last; ++i) {
                float xyz[3];
                for (int d = 0; d < 3; ++d) xyz[d] = float(curve.points[i][d]/s.spacing[d]);
                bytes.append(reinterpret_cast<const char*>(xyz), 12);
                if (i > first) {
                    const auto& p = curve.points[i-1];
                    const auto& q = curve.points[i];
                    local.length[family] += std::hypot(q[0]-p[0], q[1]-p[1], q[2]-p[2]);
                }
            }
            ++local.fibres[family];
            local.points[family] += n;
        };
        for (const auto& curve : curves) {
            Index first = 0;
            for (Index i = 0; i <= curve.points.size(); ++i) {
                if (i < curve.points.size() && owned(curve.points[i])) continue;
                emit(curve, first, i);
                first = i+1;
            }
        }
    }

    void trace(const Block& b) {
        const auto start = Clock::now();
        Dims lo, size;
        for (int d = 0; d < 3; ++d) {
            lo[d] = b.lo[d] > s.halo ? b.lo[d]-s.halo : 0;
            size[d] = std::min(cells[d], b.hi[d]+s.halo)-lo[d];
        }
        if (s.ridge) {
            Totals local;
            ++local.blocks;
            std::string bytes, pairs;
            std::vector<Fragment> fragments;
            ridge_block(b, lo, size, local, fragments);
            join(fragments, local, bytes, pairs);
            commit(b, local, bytes, start, pairs);
            return;
        }
        const Index count = size[0]*size[1]*size[2], area = cells[1]*cells[2];
        std::vector<U8> maps(2*count);
        for (Index c = 0; c < 2; ++c)
            for (Index z = 0; z < size[0]; ++z) {
                const auto& layer = layers[(lo[0]+z)/half];
                const U8* source = layer.data.data() + (c*layer.depth + (lo[0]+z)%half)*area;
                for (Index y = 0; y < size[1]; ++y)
                    std::memcpy(maps.data() + c*count + (z*size[1]+y)*size[2],
                                source + (lo[1]+y)*cells[2] + lo[2], size[2]);
            }
        // The tracer seeds only where the two maps reach this sum.
        bool signal = false;
        for (Index z = b.lo[0]; !signal && z < b.hi[0]; ++z)
            for (Index y = b.lo[1]; !signal && y < b.hi[1]; ++y) {
                const Index at = ((z-lo[0])*size[1] + (y-lo[1]))*size[2] + (b.lo[2]-lo[2]);
                for (Index x = 0; x < b.hi[2]-b.lo[2]; ++x)
                    if (int(maps[at+x]) + int(maps[count+at+x]) >= 40) {
                        signal = true;
                        break;
                    }
            }
        Totals local;
        ++local.blocks;
        std::string bytes;
        if (!signal) ++local.empty_blocks;
        else {
            Geometry geometry;
            for (int d = 0; d < 3; ++d) {
                geometry.spacing[d] = s.spacing[d];
                geometry.origin[d] = s.spacing[d]*double(s.lo[2-d] + 2*lo[2-d]);
            }
            std::vector<U8> source;
            if (s.source_check) source_box(lo, size, source);
            const Index samples = 8*count;
            auto traced = qual_lattice_curves(maps.data(), maps.data()+count, {size[0], size[1], size[2]},
                                              geometry, 2, s.lock, 1,
                                              s.source_check ? source.data() : nullptr,
                                              s.source_check ? source.data()+samples : nullptr);
            local.seeds = traced.seeds;
            local.no_normal = traced.no_normal;
            local.off_plane = traced.off_plane;
            local.drift = traced.drift;
            local.consensus = traced.consensus;
            local.skipped = traced.skipped_seeds;
            write_curves(b, traced.curves, local, bytes);
        }
        commit(b, local, bytes, start);
    }

    void add(const Totals& local, const std::string& bytes, const std::string& pairs) {
        output.write(bytes.data(), std::streamsize(bytes.size()));
        if (!pairs.empty()) pair_output.write(pairs.data(), std::streamsize(pairs.size()));
        for (int f = 0; f < 2; ++f) {
            totals.fibres[f] += local.fibres[f];
            totals.points[f] += local.points[f];
            totals.length[f] += local.length[f];
        }
        totals.joins += local.joins;
        totals.open_ends += local.open_ends;
        for (Index k = 0; k < totals.pairs.size(); ++k) totals.pairs[k] += local.pairs[k];
    }

    void commit(const Block& b, const Totals& local, const std::string& bytes, Clock::time_point start,
                const std::string& pairs = {}) {
        trace_ns += std::uint64_t(seconds(start)*1e9);
        {
            std::lock_guard lock(output_guard);
            add(local, bytes, pairs);
            totals.seeds += local.seeds;
            totals.no_normal += local.no_normal;
            totals.off_plane += local.off_plane;
            totals.drift += local.drift;
            totals.consensus += local.consensus;
            totals.kinks += local.kinks;
            totals.skipped += local.skipped;
            totals.blocks += local.blocks;
            totals.empty_blocks += local.empty_blocks;
        }
        std::lock_guard lock(state);
        auto& row = rows[b.row];
        if (--row.remaining) return;
        for (Index l = row.first; l <= row.last; ++l)
            if (!--layers[l].users) {
                std::vector<U8>().swap(layers[l].data);
                std::vector<Core>().swap(layers[l].cores);
                std::vector<std::vector<RidgeNode>>().swap(layers[l].nodes);
                --live;
            }
        room.notify_all();
    }

    static Index job_capacity(const Settings& settings) {
        const Index win_bytes = settings.window * settings.window * settings.window;
        const Index byte_cap = std::max<Index>(4 * settings.batch, (Index{256} << 20) / std::max<Index>(1, win_bytes));
        const Index wanted = std::max<Index>(32, 8 * settings.batch);
        return std::min(wanted, byte_cap);
    }

public:
    Stream(const Settings& settings, const VolumeSource& reader, const RunOptions& run)
        : s(settings), ct(reader), options(run), core(s.window-2*s.border), half(core/2),
          plane(s.size[1]*s.size[2]), jobs(job_capacity(settings), "fibre stream"),
          replies(settings.ridge ? 16 : 4, "fibre stream"), blocks(~Index{0}, "fibre stream") {
        for (int d = 0; d < 3; ++d) {
            cells[d] = s.size[d]/2;
            windows[d] = (cells[d]+half-1)/half;
            for (Index i = 0; i < windows[d]; ++i) origin[d].push_back(core*i);
            if (2*cells[d] >= core) origin[d].back() = 2*cells[d]-core;
        }
        require(windows[0]*windows[1]*windows[2] <= (Index{1} << 40), "too many windows");
        layers.resize(windows[0]);
        for (Index l = 0; l < layers.size(); ++l)
            layers[l].depth = std::min(half, cells[0]-half*l);
        const auto z = cuts(cells[0], s.block), y = cuts(cells[1], s.block), x = cuts(cells[2], s.block);
        rows.resize(z.size()-1);
        for (Index r = 0; r < rows.size(); ++r) {
            auto& row = rows[r];
            row.first = (z[r] > s.halo ? z[r]-s.halo : 0)/half;
            row.last = (std::min(cells[0], z[r+1]+s.halo)-1)/half;
            for (Index l = row.first; l <= row.last; ++l) ++layers[l].users;
            cap = std::max(cap, row.last-row.first+3);
            for (Index i = 0; i+1 < y.size(); ++i)
                for (Index k = 0; k+1 < x.size(); ++k)
                    row.blocks.push_back({r, {z[r], y[i], x[k]}, {z[r+1], y[i+1], x[k+1]}});
        }
    }

    std::uint64_t window_count() const { return windows[0]*windows[1]*windows[2]; }

    // Returns false after a stop request.
    bool run(std::vector<std::unique_ptr<Worker>>& workers, const Path& file, Json::Object& report) {
        const auto begin = Clock::now();
        output.open(file, std::ios::binary);
        output.exceptions(std::ios::failbit|std::ios::badbit);
        output.write("SPZFIBR1", 8);
        const bool with_pairs = s.ridge && !s.pair_lags.empty();
        if (with_pairs) {
            auto name = file;
            pair_output.open(name.replace_filename("pairs.partial"), std::ios::binary);
            pair_output.exceptions(std::ios::failbit|std::ios::badbit);
            pair_output.write("SPZPAIR1", 8);
        }
        std::vector<std::thread> pool;
        feeding = workers.size();
        for (auto& worker : workers) {
            pool.emplace_back([&, w = worker.get()] {
                try {
                    feed(*w);
                    if (!--feeding) replies.close();
                } catch (...) { fail(); }
            });
            pool.emplace_back([&] { try { store(); } catch (...) { fail(); } });
        }
        for (Index t = 0; t < s.tracers; ++t)
            pool.emplace_back([&] {
                try {
                    std::vector<Block> one;
                    for (;;) {
                        one.clear();
                        if (!blocks.pop(one, 1)) return;
                        trace(one[0]);
                    }
                } catch (...) { fail(); }
            });
        bool paused = false;
        try {
            std::vector<U8> slab(s.window*plane), next(s.window*plane);
            read_planes(slab, 0);
            close_slab(slab, nullptr, 0);
            auto mark = Clock::now();
            for (Index layer = 0; layer < layers.size(); ++layer) {
                {
                    std::unique_lock lock(state);
                    while (!room.wait_for(lock, std::chrono::milliseconds(200),
                                          [&] { return live < cap || stopped(); })) {}
                    if (stopped()) { paused = !failed; break; }
                    auto& l = layers[layer];
                    if (s.ridge) l.nodes.assign(2*windows[1]*windows[2], {});
                    else l.data.assign(2*l.depth*cells[1]*cells[2], 0);
                    if (!s.ridge && s.source_check) l.cores.resize(windows[1]*windows[2]);
                    l.pending = windows[1]*windows[2];
                    ++live;
                }
                // Decode the next planes while this layer feeds the devices.
                std::exception_ptr ahead_error;
                std::thread ahead;
                if (layer+1 < layers.size())
                    ahead = std::thread([&] {
                        try { read_planes(next, layer+1); } catch (...) { ahead_error = std::current_exception(); }
                    });
                std::exception_ptr local;
                try {
                    parallel(s.readers, windows[1]*windows[2], [&](Index i) {
                        if (stopped()) throw std::runtime_error("fibre stream interrupted");
                        Job job{layer, i/windows[2], i%windows[2], {}};
                        if (!extract(slab, job.y, job.x, job.data)) {
                            ++air;
                            window_done(layer);
                        } else jobs.push(std::move(job));
                    });
                } catch (...) { local = std::current_exception(); }
                if (ahead.joinable()) ahead.join();
                if (local) std::rethrow_exception(local);
                if (ahead_error) std::rethrow_exception(ahead_error);
                if (layer+1 < layers.size()) {
                    close_slab(next, &slab, layer+1);
                    slab.swap(next);
                }
                if (seconds(mark) >= 15) {
                    mark = Clock::now();
                    char msg[192];
                    (void)std::snprintf(msg, sizeof msg,
                                        "fibres: layer %zu of %zu, %llu windows predicted, %llu air, %.0f s",
                                        layer+1, layers.size(), static_cast<unsigned long long>(predicted.load()),
                                        static_cast<unsigned long long>(air.load()), seconds(begin));
                    events::emit_diagnostic(events::Level::info, "fibres", msg);
                }
                events::progress("fibres", layer+1, layers.size());
            }
            jobs.close();
        } catch (...) { fail(); }
        if (paused) {
            jobs.abort();
            replies.abort();
            blocks.abort();
        }
        for (auto& t : pool) t.join();
        // A stop request interrupts the workers through the same path as a failure.
        if (error && !(options.stop && options.stop())) std::rethrow_exception(error);
        if (error || paused) return false;
        {
            // An end stays open when the other block cut the fibre at that link.
            Totals local;
            std::string bytes, pairs;
            std::vector<std::shared_ptr<Fragment>> rest;
            std::unordered_set<const Fragment*> seen;
            seen.reserve(pending.size());
            for (const auto& [key, fragment] : pending) {
                (void)key;
                ++local.open_ends;
                if (seen.insert(fragment.get()).second) rest.push_back(fragment);
            }
            pending.clear();
            for (const auto& fragment : rest) publish(*fragment, local, bytes, pairs);
            add(local, bytes, pairs);
        }
        output.close();
        if (with_pairs) pair_output.close();
        const auto real = [](double x) {
            char text[64]{};
            (void)std::snprintf(text, sizeof text, "%.3f", x);
            return Json(Json::Number{text});
        };
        const auto whole = [](std::uint64_t n) { return Json(Json::Number{std::to_string(n)}); };
        const double wall = seconds(begin);
        Json::Object fibres, cut, time, win;
        fibres["vertical"] = whole(totals.fibres[0]);
        fibres["horizontal"] = whole(totals.fibres[1]);
        fibres["points"] = whole(totals.points[0]+totals.points[1]);
        fibres["vertical_mm"] = real(totals.length[0]/1000);
        fibres["horizontal_mm"] = real(totals.length[1]/1000);
        cut["seeds"] = whole(totals.seeds);
        cut["skipped_seeds"] = whole(totals.skipped);
        cut["no_normal"] = whole(totals.no_normal);
        cut["off_plane"] = whole(totals.off_plane);
        cut["drift"] = whole(totals.drift);
        cut["consensus"] = whole(totals.consensus);
        cut["kinks"] = whole(totals.kinks);
        win["total"] = whole(window_count());
        win["air"] = whole(air.load());
        win["predicted"] = whole(predicted.load());
        win["per_second"] = real(wall > 0 ? double(predicted.load())/wall : 0);
        // Unpooled probabilities of all predicted windows, plain and as held in memory.
        Json::Object unpooled;
        unpooled["plain_bytes"] = whole(plain_bytes.load());
        unpooled["held_bytes"] = whole(held_bytes.load());
        report["source_maps"] = Json(unpooled);
        report["ridge_nodes"] = whole(node_count.load());
        if (s.ridge) {
            Json::Object faces;
            faces["joined"] = whole(totals.joins);
            faces["open_ends"] = whole(totals.open_ends);
            report["block_faces"] = Json(faces);
            Json::List lags, counts;
            for (Index k = 0; k < s.pair_lags.size(); ++k) {
                lags.push_back(real(s.pair_lags[k]));
                counts.push_back(whole(totals.pairs[k]));
            }
            Json::Object pairs;
            pairs["lags_um"] = Json(lags);
            pairs["counts"] = Json(counts);
            report["pairs"] = Json(pairs);
        }
        time["wall_seconds"] = real(wall);
        time["read_seconds"] = real(double(read_ns.load())/1e9);
        time["worker_seconds"] = real(double(predict_ns.load())/1e9);
        time["trace_thread_seconds"] = real(double(trace_ns.load())/1e9);
        report["fibre_totals"] = Json(fibres);
        report["block_counters"] = Json(cut);
        report["windows"] = Json(win);
        report["timing"] = Json(time);
        report["trace_blocks"] = whole(totals.blocks);
        report["empty_trace_blocks"] = whole(totals.empty_blocks);
        return true;
    }
};

} // namespace

std::string fibre_stream(const Path& config, const Path& provider, const Path& checkpoint,
                         const std::string& selection, const RunOptions& options, const Path& precision_profile) {
    require(!options.keep_sweeps,"fibre inference has no sweep retention");
    const bool tune = selection=="auto";
    const auto devices = tune ? host::automatic(host::discover(),true) : selection;
    require(provider.is_absolute(), "the provider path must be absolute");
    VolumeSource ct_source;
    auto s = parse(config, ct_source);
    const auto profile = stream::precision_profile(precision_profile);
    if (!profile.empty()) s.precision_profile_sha256 = file_hash(profile);
    std::vector<std::string> names;
    for (std::size_t at = 0; at <= devices.size();) {
        const auto end = std::min(devices.find(',', at), devices.size());
        names.push_back(devices.substr(at, end-at));
        require(!names.back().empty() && names.size() <= 16, "invalid device list");
        at = end+1;
    }
    const auto out = fs::absolute(options.output);
    require(!out.empty() && !fs::exists(fs::symlink_status(out)), "choose a new output directory");
    // The digests describe the inputs as they were before the run.
    const auto weights = file_hash(checkpoint), launcher = file_hash(provider);
    wf::sys::require_io(fs::create_directory(out), "cannot create the output directory", out);
    const auto stage = out/"stage";
    wf::sys::require_io(fs::create_directory(stage), "cannot create the worker directory", stage);

    Json::Object result;
    const auto halted = [&] {
        result["status"] = Json(std::string("STOPPED"));
        result["output"] = Json(out.string());
        return Json(result).dump();
    };
    Stream stream(s, ct_source, options);
    events::Stage watched("fibres");
    events::log_info("fibres", "starting fibre stream",
                     R"({"devices":)" + quote_json(devices) +
                     R"(,"workers":)" + std::to_string(names.size()) +
                     R"(,"window":)" + std::to_string(s.window) +
                     R"(,"border":)" + std::to_string(s.border) +
                     R"(,"batch":)" + std::to_string(s.batch) +
                     R"(,"precision":)" + quote_json(s.precision) +
                     R"(,"tracer":)" + quote_json(s.ridge ? "ridge" : "qual") +
                     R"(,"windows":)" + std::to_string(stream.window_count()) + "}");
    const auto begin = Clock::now();
    const auto stop = [&] { return bool(options.stop && options.stop()); };
    std::vector<std::unique_ptr<Worker>> workers;
    for (const auto& name : names) {
        const auto folder = stage/std::to_string(workers.size());
        wf::sys::require_io(fs::create_directory(folder), "cannot create the worker directory", folder);
        workers.push_back(std::make_unique<Worker>(provider, checkpoint, name, folder, s, stop, tune, profile,
                                                   options.checkpoint_sha256));
    }
    try {
        for (auto& worker : workers) worker->ready();
    } catch (...) {
        if (stop()) { watched.done("paused"); return halted(); }
        throw;
    }
    const double load = seconds(begin);
    {
        char load_buf[64]{};
        (void)std::snprintf(load_buf, sizeof load_buf, "%.3f", load);
        events::log_info("fibres", std::string("model workers ready in ") + load_buf + " s",
                         R"({"workers":)" + std::to_string(workers.size()) +
                         R"(,"load_seconds":)" + load_buf + "}");
    }

    const auto whole = [](std::uint64_t n) { return Json(Json::Number{std::to_string(n)}); };
    const auto list = [&](std::initializer_list<std::uint64_t> values) {
        Json::List items;
        for (auto v : values) items.push_back(whole(v));
        return Json(items);
    };
    Json::Object report;
    if (!stream.run(workers, out/"fibres.partial", report)) {
        events::log_warn("fibres", "fibre stream stopped before completion");
        watched.done("paused");
        return halted();
    }
    // Every reply has arrived. A worker that fails to exit cannot change the fibres.
    bool clean = true;
    for (auto& worker : workers)
        try { worker->finish(); } catch (const std::exception& e) {
            clean = false;
            events::log_warn("fibres", std::string("worker shutdown warning: ") + e.what());
        }
    std::error_code ec;
    report["effective_engine"] = Json();
    // A worker may leave its seconds per stage. They are a report: a missing or
    // malformed file leaves the receipt without them.
    {
        std::map<std::string, double> stages;
        std::uint64_t batches = 0, files = 0;
        bool native = true;
        try {
            for (const auto& worker : workers) {
                const auto& path = worker->timing;
                require(fs::is_directory(fs::symlink_status(path.parent_path())) &&
                        fs::is_regular_file(fs::symlink_status(path)) && fs::hard_link_count(path) == 1,
                        "missing or linked worker report");
                const auto record = read_json(path);
                const bool confirmed = record.has("engine") && record.at("engine").str() == "native";
                native = native && confirmed;
                const auto count = record.at("batches").size_value();
                require(count <= std::numeric_limits<std::uint64_t>::max() - batches,
                        "worker batch count overflow");
                batches += count;
                for (const auto& [key, value] : record.at("seconds").object()) {
                    const double seconds = value.number();
                    require(std::isfinite(seconds) && seconds >= 0, "invalid worker stage time");
                    auto& total = stages[key];
                    total += seconds;
                    require(std::isfinite(total), "worker stage time overflow");
                }
                ++files;
            }
        } catch (const std::exception&) { files = 0; }
        if (files == workers.size()) {
            if (native && clean)
                report["effective_engine"] = Json(std::string("native"));
            Json::Object times;
            for (const auto& [key, seconds] : stages) {
                char value[64];
                // Use scientific notation before the fixed representation exceeds the JSON token limit.
                const auto [end, ec] = seconds >= 1e16
                    ? std::to_chars(value, value + sizeof value, seconds, std::chars_format::scientific)
                    : std::to_chars(value, value + sizeof value, seconds, std::chars_format::fixed, 3);
                require(ec == std::errc{}, "cannot encode worker duration");
                times[key] = Json(Json::Number{std::string(value, end)});
            }
            Json::Object summary;
            summary["workers"] = whole(files);
            summary["batches"] = whole(batches);
            summary["seconds"] = Json(times);
            report["worker_stages"] = Json(summary);
        }
    }
    ct_source.verify_pin();
    require(file_hash(checkpoint) == weights && file_hash(provider) == launcher && file_hash(config) == s.digest &&
            (profile.empty() || file_hash(profile) == s.precision_profile_sha256), "fibre inputs changed during inference");
    fs::remove_all(stage, ec);
    fs::rename(out/"fibres.partial", out/"fibres.bin");
    const bool with_pairs = fs::exists(out/"pairs.partial");
    if (with_pairs) fs::rename(out/"pairs.partial", out/"pairs.bin");
    events::log_info("fibres", "fibre stream complete",
                     R"({"windows":)" + report.at("windows").dump() +
                     R"(,"fibre_totals":)" + report.at("fibre_totals").dump() +
                     R"(,"timing":)" + report.at("timing").dump() + "}");
    watched.done("ok");

    char text[64]{};
    (void)std::snprintf(text, sizeof text, "%.3f", load);
    report["schema"] = Json(std::string("sprezzatura-fibres-receipt-v1"));
    report["status"] = Json(std::string("TRACED"));
    report["config_sha256"] = Json(s.digest);
    report["checkpoint_sha256"] = Json(weights);
    report["provider_sha256"] = Json(launcher);
    report["binary_sha256"] = Json(options.binary_sha256);
    report["ct"] = ct_source.is_remote() ? Json(ct_source.cache()->stats().canonical_url) : Json(s.ct.string());
    report["lo_zyx"] = list({s.lo[0], s.lo[1], s.lo[2]});
    report["shape_zyx"] = list({s.size[0], s.size[1], s.size[2]});
    Json::List spacing;
    for (double h : s.spacing) {
        char value[64];
        const auto end = std::to_chars(value, value+sizeof value, h);
        Json::Number number{std::string(value, std::size_t(end.ptr-value))};
        spacing.emplace_back(std::move(number));
    }
    report["spacing_xyz"] = Json(spacing);
    report["coordinates"] = Json(std::string("source voxel index, XYZ, float32"));
    report["window"] = whole(s.window);
    report["border"] = whole(s.border);
    report["batch"] = whole(s.batch);
    report["precision"] = Json(s.precision);
    if (!s.precision_profile_sha256.empty())
        report["precision_profile_sha256"] = Json(s.precision_profile_sha256);
    report["engine"] = Json(s.engine);
    report["requested_engine"] = Json(s.engine);
    report["air"] = whole(std::uint64_t(s.air));
    report["devices"] = whole(names.size());
    report["readers"] = whole(s.readers);
    report["tracers"] = whole(s.tracers);
    report["trace_block"] = whole(s.block);
    report["trace_halo"] = whole(s.halo);
    report["sheet_lock"] = Json(s.lock.enabled);
    report["source_check"] = Json(!s.ridge && s.source_check);
    report["tracer"] = Json(s.tracer);
    report["tracing"] = s.tracing;
    if (s.ridge && s.lock.enabled && s.lock.consensus && s.consensus.passes) {
        char value[64];
        const auto end = std::to_chars(value, value+sizeof value, s.consensus.spacing);
        report["sheet_spacing_um"] = Json(Json::Number{std::string(value, end.ptr)});
    }
    report["absent_chunk_reads"] = whole(ct_source.absent_chunk_reads());
    if (ct_source.is_remote()) {
        report["remote_sources"] = Json(Json::Object{{"ct", ct_source.remote_receipt_json()}});
    }
    report["worker_exit"] = Json(std::string(clean ? "clean" : "failed after the last reply"));
    // Peak resident memory of the coordinator; the workers are not included.
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    report["peak_resident_bytes"] = whole(std::uint64_t(usage.ru_maxrss)*1024);
    report["model_load_seconds"] = Json(Json::Number{text});
    report["fibres_bytes"] = whole(fs::file_size(out/"fibres.bin"));
    if (with_pairs) report["pairs_bytes"] = whole(fs::file_size(out/"pairs.bin"));
    {
        std::ofstream file(out/"fibres.json.partial");
        file.exceptions(std::ios::failbit|std::ios::badbit);
        file << Json(report).dump() << '\n';
    }
    fs::rename(out/"fibres.json.partial", out/"fibres.json");
    result["status"] = Json(std::string("TRACED"));
    result["fibres"] = Json((out/"fibres.bin").string());
    if (with_pairs) result["pairs"] = Json((out/"pairs.bin").string());
    result["receipt"] = Json((out/"fibres.json").string());
    result["requested_engine"] = report.at("requested_engine");
    result["effective_engine"] = report.at("effective_engine");
    result["windows"] = report.at("windows");
    result["timing"] = report.at("timing");
    result["fibre_totals"] = report.at("fibre_totals");
    return Json(result).dump();
}

} // namespace wf::flow
