#include "serve.hpp"
#include "adaptive.hpp"
#include "log.hpp"
#include <map>

#include "npz.hpp"
#include "qual.hpp"
#include "quant/runtime.hpp"
#include "quant/adapter.hpp"
#include "quant/emulation.hpp"
#include "surface.hpp"
#include "wf/json.hpp"

#include <openssl/evp.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>

namespace wf::nn {
namespace {

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

std::size_t whole(const std::string& text, std::size_t least, std::size_t most, const char* what) {
    require(!text.empty() && text.size() <= 9 && text.find_first_not_of("0123456789") == std::string::npos, what);
    const std::size_t value = std::stoul(text);
    require(value >= least && value <= most, what);
    return value;
}

// The private duplex socket the host leaves at fd 0.
struct Host {
    // False if the host closed the stream before the first byte.
    bool receive(void* data, std::size_t count, bool may_end = false) {
        auto* p = static_cast<unsigned char*>(data);
        for (std::size_t done = 0; done < count;) {
            const auto n = ::recv(0, p+done, count-done, 0);
            if (n < 0 && errno == EINTR) continue;
            if (n == 0 && !done && may_end) return false;
            require(n > 0, "host closed the stream inside a batch");
            done += std::size_t(n);
        }
        return true;
    }
    void send(const void* data, std::size_t count) {
        const auto* p = static_cast<const unsigned char*>(data);
        for (std::size_t done = 0; done < count;) {
#ifdef MSG_NOSIGNAL
            const auto n = ::send(0, p+done, count-done, MSG_NOSIGNAL);
#else
            const auto n = ::send(0, p+done, count-done, 0);
#endif
            if (n < 0 && errno == EINTR) continue;
            require(n > 0, "host closed the stream");
            done += std::size_t(n);
        }
    }
};

// Seconds per stage of a stream worker, written to the staging directory when the host closes.
class Stages {
    Backend& backend;
    std::vector<std::pair<std::string, double>> seconds;
    std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
public:
    std::size_t batches = 0, windows = 0;
    Stages(Backend& b, std::initializer_list<const char*> names) : backend(b) {
        for (const char* name : names) seconds.push_back({name, 0});
    }
    void start() { last = std::chrono::steady_clock::now(); }
    void mark(const char* name) {
        backend.wait();
        const auto now = std::chrono::steady_clock::now();
        for (auto& [key, value] : seconds)
            if (key == name) value += std::chrono::duration<double>(now-last).count();
        last = now;
    }
    void write(const std::filesystem::path& directory) const {
        const auto path = directory/("timing-"+std::to_string(::getpid())+".json");
        const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
        if (fd < 0) return;
        std::string json = "{\"engine\":\"native\",\"batches\":" + std::to_string(batches) + ",\"windows\":" + std::to_string(windows) +
                           ",\"seconds\":{";
        char text[64];
        for (std::size_t i = 0; i < seconds.size(); ++i) {
            (void)std::snprintf(text, sizeof text, "%.6f", seconds[i].second);
            json += (i ? "," : "") + std::string("\"") + seconds[i].first + "\":" + text;
        }
        json += "}}";
        std::size_t off = 0;
        while (off < json.size()) {
            const ssize_t n = ::write(fd, json.data() + off, json.size() - off);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            off += std::size_t(n);
        }
        (void)::close(fd);
    }
};

std::string layout() {
    const char* text = std::getenv("SPREZZATURA_NN_LAYOUT");
    return text && *text ? text : "first";
}

void trust(const Checkpoint& checkpoint) {
    authenticate_checkpoint(checkpoint.sha256);
}

std::map<std::string, Array> below(const Checkpoint& checkpoint, const std::string& prefix) {
    std::map<std::string, Array> out;
    for (const auto& [name, array] : checkpoint.tensors)
        if (name.rfind(prefix, 0) == 0) out[name.substr(prefix.size())] = array;
    return out;
}

std::string digest(const std::string& data);

int fibres(const std::vector<std::string>& a) {
    require((a.size() == 11 || a.size() == 12) && a[4] == "--stream", "usage: fibre-unet DEVICE CHECKPOINT STAGE --stream WINDOW BORDER BATCH PRECISION ENGINE OUTPUT");
    const std::size_t window = whole(a[5], 1, 1024, "invalid stream geometry");
    const std::size_t border = whole(a[6], 0, 512, "invalid stream geometry");
    const std::size_t batch = whole(a[7], 1, 64, "invalid stream geometry");
    const std::string &precision = a[8], &engine = a[9], &output = a[10];
    require(window%64 == 0 && border%2 == 0 && 2*border < window, "invalid stream geometry");
    require((precision == "fp32" || precision == "bf16") && (engine == "eager" || engine == "compile"),
            "invalid stream options");
    require(output == "pooled" || output == "both" || output == "nodes", "invalid stream output");
    require(output != "nodes" || border >= 8, "ridge nodes need a border of at least 8 samples");
    const auto [checkpoint, weight_prefix] = read_fibre_checkpoint(a[2]);
    auto backend = make_backend(a[1], precision, layout());
    const auto profile = quant::RuntimeProfile::load(digest);
    if (a.size() == 12) require(profile && profile.sha == a[11], "Qual precision profile changed");
    const bool measure_margin = profile.adaptive && profile.json.at("adaptive").has("metric");
    if (measure_margin)
        require(profile.json.at("adaptive").at("metric").str() == "ridge-margin-v1" && border >= 8,
                "unsupported Qual risk metric or border");
    const QualNet net = [&] {
        auto weights = below(checkpoint, weight_prefix);
        if (profile) {
            require(!profile.json.has("output_adapter"), "Qual does not support Winding adapters");
            profile.check(precision, layout(), backend->describe());
            require(batch == 1 && window == profile.side && border == profile.border,
                    "Qual precision profile needs batch one and matching geometry");
            quant::install(*backend, weights, profile.json, "qual", a[1], window, checkpoint.sha256, profile.accelerate);
            log_msg(LogLevel::info, "nn.serve", "Qual precision profile " + profile.sha);
        }
        return QualNet(*backend, weights);
    }();
    std::unique_ptr<Backend> reference;
    std::unique_ptr<QualNet> reference_net;
    const auto multiple = net.multiple();
    require(window%multiple[0] == 0 && window%multiple[1] == 0 && window%multiple[2] == 0,
            "the window does not fit the network strides");
    log_msg(LogLevel::info, "nn.serve",
            "sprezzatura-nn: fibre U-Net, " + std::to_string(net.stages()) + " stages, " + backend->describe());
    const std::size_t size = window*window*window;
    std::vector<std::uint8_t> raw(batch*size), reply;
    BatchControl control;
    const bool tune = adaptive(a[1]);
    std::vector<std::uint8_t> combined;
    Host host;
    Stages stages(*backend, {"receive", "normalize", "network", "softmax", "measure", "reply"});
    host.send("R", 1);
    unsigned char head[5];
    while (host.receive(head, 1, true)) {
        stages.start();  // the wait for the host is not a stage
        host.receive(head+1, 4);
        const std::size_t count = std::size_t(head[1]) | (std::size_t(head[2]) << 8) |
                                  (std::size_t(head[3]) << 16) | (std::size_t(head[4]) << 24);
        require(head[0] == 'B' && count >= 1 && count <= batch, "invalid stream request");
        host.receive(raw.data(), count*size);
        stages.mark("receive");
        combined.clear();
        auto predict = [&](std::size_t offset, std::size_t length) {
            auto x = backend->bytes({length, 1, window, window, window}, raw.data()+offset*size);
            backend->standardise(x, 10);
            stages.mark("normalize");
            auto logits = net.forward(x);
            x = {};
            stages.mark("network");
            auto probabilities = backend->fibre_probabilities(logits);
            std::array<std::vector<flow::RidgeNode>, 2> measured;
            const auto retry = [&] {
                if (!profile.adaptive) return false;
                const auto values = backend->download(probabilities);
                if (!measure_margin) return profile.fallback(values);
                for (float v : values) if (!(v >= 0 && v <= 1)) return true;
                double risk = 0;
                measured = backend->ridge_nodes(probabilities, 0, border, {.margin_risk = &risk});
                return risk >= profile.threshold;
            }();
            if (retry) {
                if (!reference) {
                    reference = make_backend(a[1], precision, layout());
                    reference_net = std::make_unique<QualNet>(*reference, below(checkpoint, weight_prefix));
                }
                auto input = reference->bytes({1, 1, window, window, window}, raw.data()+offset*size);
                reference->standardise(input, 10);
                probabilities = reference->fibre_probabilities(reference_net->forward(input));
                reference->wait();
                log_msg(LogLevel::warn, "nn.serve", "Qual adaptive BF16 retry");
            }
            logits = {};
            stages.mark("softmax");
            reply.clear();
            if (output == "nodes") {
                for (std::size_t i = 0; i < length; ++i) {
                    // An adaptive profile has batch one and can reuse its measured nodes.
                    if (!measure_margin || retry) measured = backend->ridge_nodes(probabilities, i, border, {});
                    for (const auto& nodes : measured) {
                        for (const auto& node : nodes) {
                            for (float v : node.position) require(std::isfinite(v), "nonfinite ridge position");
                            for (float v : node.direction) require(std::isfinite(v), "nonfinite ridge direction");
                            for (float v : node.normal) require(std::isfinite(v), "nonfinite ridge normal");
                            require(std::isfinite(node.strength), "nonfinite ridge strength");
                        }
                        require(nodes.size() <= std::numeric_limits<std::uint32_t>::max(), "too many ridge nodes");
                        const auto n = std::uint32_t(nodes.size());
                        const unsigned char prefix[4]{(unsigned char)n, (unsigned char)(n >> 8), (unsigned char)(n >> 16),
                                                      (unsigned char)(n >> 24)};
                        reply.insert(reply.end(), prefix, prefix+4);
                        if (!nodes.empty()) {
                            const auto* bytes = reinterpret_cast<const std::uint8_t*>(nodes.data());
                            reply.insert(reply.end(), bytes, bytes+nodes.size()*sizeof(flow::RidgeNode));
                        }
                    }
                }
            } else {
                require(backend->fibre_bytes(probabilities, border, output == "both", reply),
                        "nonfinite fibre predictions");
            }
            stages.mark("measure");
            if (tune) combined.insert(combined.end(),reply.begin(),reply.end());
        };
        if (tune) control.process(count,batch,predict,device_memory);
        else predict(0,count);
        const auto& payload = tune ? combined : reply;
        host.send("Y", 1);
        host.send(payload.data(), payload.size());
        ++stages.batches;
        stages.windows += count;
        stages.mark("reply");
    }
    stages.write(a[3]);
    return 0;
}

// Separable interior border ramp in (0, 1] of a window, at every `ratio`-th voxel.
// Cached per (shape, ratio) because scroll windows repeat identical geometry.
const std::vector<float>& feather(std::array<std::size_t, 3> shape, std::size_t ratio) {
    static std::mutex cache_mutex;
    static std::map<std::array<std::size_t, 4>, std::vector<float>> cache;
    const std::array<std::size_t, 4> key{shape[0], shape[1], shape[2], ratio};
    std::lock_guard lock(cache_mutex);
    if (const auto it = cache.find(key); it != cache.end()) return it->second;
    std::vector<double> factors[3];
    std::size_t total = 1;
    for (int a = 0; a < 3; ++a) {
        const double n = double(shape[std::size_t(a)]), ramp = std::min(16., std::max(1., n/4));
        factors[a].reserve((shape[std::size_t(a)] + ratio - 1) / ratio);
        for (std::size_t i = 0; i < shape[std::size_t(a)]; i += ratio) {
            const double edge = std::min(double(i)+.5, n-.5-double(i));
            factors[a].push_back(std::clamp(edge/ramp, 1e-3, 1.));
        }
        total *= factors[a].size();
    }
    std::vector<float> out;
    out.reserve(total);
    for (const double z : factors[0])
        for (const double y : factors[1])
            for (const double x : factors[2]) out.push_back(float(z*y*x));
    return cache.emplace(key, std::move(out)).first->second;
}

bool grad_fp32_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("SPREZZATURA_NN_GRAD_FP32");
        return v && v[0] == '1' && !v[1];
    }();
    return enabled;
}

std::vector<std::uint8_t> archive(const WindingNodes& w, const std::vector<float>& weights) {
    const std::vector<std::size_t> grid{w.nodes[0], w.nodes[1], w.nodes[2]};
    const std::vector<std::size_t> vectors{w.nodes[0], w.nodes[1], w.nodes[2], 3};
    const std::vector<std::size_t> channels{w.nodes[0], w.nodes[1], w.nodes[2], w.channels};
    const bool grad32 = grad_fp32_enabled();
    const std::size_t grad_bytes = w.grad_phi_xyz.size() * (grad32 ? 4u : 8u);
    const std::size_t expected = w.surface_prob.size()*4 + w.normal_xyz.size()*4 + w.phase.size()*4 +
                                 grad_bytes + weights.size()*4 + w.embedding.size()*2 + 4096;
    Npz npz;
    npz.reserve(expected);
    npz.add("surface_prob", "<f4", grid, w.surface_prob.data(), w.surface_prob.size()*4);
    npz.add("normal_xyz", "<f4", vectors, w.normal_xyz.data(), w.normal_xyz.size()*4);
    npz.add("phase", "<f4", grid, w.phase.data(), w.phase.size()*4);
    if (grad32) {
        std::vector<float> gf(w.grad_phi_xyz.size());
        for (std::size_t i = 0; i < w.grad_phi_xyz.size(); ++i) gf[i] = float(w.grad_phi_xyz[i]);
        npz.add("grad_phi_xyz", "<f4", vectors, gf.data(), gf.size()*4);
    } else {
        npz.add("grad_phi_xyz", "<f8", vectors, w.grad_phi_xyz.data(), w.grad_phi_xyz.size()*8);
    }
    npz.add("feather", "<f4", grid, weights.data(), weights.size()*4);
    // The surface model has no embedding: its archives leave the array out.
    if (w.channels) npz.add("embedding", "<f2", channels, w.embedding.data(), w.embedding.size()*2);
    return npz.finish();
}

// True if the backend runs a convolution in its storage type. Older GPUs have no bfloat16 convolution.
bool convolves(Backend& backend) try {
    Array weight{{8, 8, 3, 3, 3}, std::vector<float>(8*8*27, 0.f)};
    const std::vector<float> zeros(8*8*8*8, 0.f);
    backend.apply(backend.convolution(weight, nullptr, {1, 1, 1}, {1, 1, 1}, false),
                  backend.upload({1, 8, 8, 8, 8}, zeros.data()));
    backend.wait();
    return true;
} catch (const std::runtime_error&) {
    return false;
}

// The host pins the provider executable separately. Pin the runtime and
// recheck its effective settings on the backend that will run the model.
std::string digest(const std::string& data) {
    unsigned char raw[32];
    std::size_t size = 0;
    require(EVP_Q_digest(nullptr, "SHA256", nullptr, data.data(), data.size(), raw, &size) == 1 &&
            size == sizeof raw, "cannot hash the winding profile");
    std::string hex;
    for (auto b : raw) {
        hex += "0123456789abcdef"[b >> 4];
        hex += "0123456789abcdef"[b & 15];
    }
    return hex;
}

std::string setting(const char* name, const char* fallback = "") {
    const char* text = std::getenv(name);
    return text && *text ? text : fallback;
}

struct WindingBackend {
    // The identity probe runs before the worker opens and verifies the pinned file.
    const quant::SurfaceInput input = quant::configured_surface_input(setting("SPREZZATURA_NN_CHECKPOINT_SHA256") == SURFACE_V3);
    std::string precision;
    std::unique_ptr<Backend> backend;

    quant::RuntimeProfile quantization;
    explicit WindingBackend(const std::string& device, bool reference = false) {
        if (!reference) quantization = quant::RuntimeProfile::load(digest);
        if (quantization) quant::check_surface_input(quantization.json, input);
        // The default precision of the PyTorch worker: bf16 on CUDA, fp32 on the CPU.
        const char* asked = std::getenv("SPREZZATURA_NN_PRECISION");
        precision = asked && *asked ? asked : device == "cpu" ? "fp32" : "bf16";
        backend = make_backend(device, precision, layout());
        if (!(asked && *asked) && precision == "bf16" && !convolves(*backend)) {
            log_msg(LogLevel::warn, "nn.serve",
                    "sprezzatura-nn: this GPU has no bfloat16 convolution; the network runs in fp32");
            precision = "fp32";
            backend = make_backend(device, precision, layout());
        }
    }

    flow::Json profile(const std::string& device, const std::string& engine) const {
        using flow::Json;
        const auto trust_override = setting("SPREZZATURA_NN_CHECKPOINT_SHA256");
        require(trust_override.empty() || (trust_override.size() == 64 &&
                trust_override.find_first_not_of("0123456789abcdef") == std::string::npos),
                "invalid winding checkpoint digest");
        Json::Object fields{
            {"device", Json(device)}, {"backend", Json(backend->describe())},
            {"precision", Json(precision)}, {"layout", Json(layout())},
            {"engine", Json(std::string("native"))}, {"requested_engine", Json(engine)},
            {"surface_input", Json(quant::input_name(input))},
            {"checkpoint_override", Json(trust_override)},
            {"attention_mib", Json(setting("SPREZZATURA_NN_ATTENTION_MIB"))},
            {"threads", Json(setting("SPREZZATURA_NN_THREADS"))}};
        if (device != "cpu") {
            fields.emplace("adaptive_batch", Json(adaptive(device)));
            fields.emplace("visible_devices", Json(setting("CUDA_VISIBLE_DEVICES")));
            fields.emplace("tf32_override", Json(setting("NVIDIA_TF32_OVERRIDE")));
            fields.emplace("cublas_workspace", Json(setting("CUBLAS_WORKSPACE_CONFIG")));
        }
        if (quantization) {
            quantization.check(precision, layout(), backend->describe());
            require(quantization.json.at("device").str() == device &&
                    quantization.json.at("model").str() == "winding",
                    "incompatible Winding precision profile");
            fields.emplace("precision_profile_sha256", Json(quantization.sha));
        }
        if (grad_fp32_enabled()) fields.emplace("grad_fp32", Json(true));
        fields.emplace("profile_sha256", Json(digest(Json(fields).dump())));
        return Json(std::move(fields));
    }
};

int winding_identity(const std::vector<std::string>& a) {
    using flow::Json;
    require(a.size() >= 3 && (a[1] == "compile" || a[1] == "eager"), "invalid winding identity request");
    Json::Object profiles;
    for (std::size_t i = 2; i < a.size(); ++i) {
        require(profiles.emplace(a[i], WindingBackend(a[i]).profile(a[i], a[1])).second,
                "duplicate winding device");
    }
    Json::Object identity{{"schema", Json(std::string("sprezzatura-winding-identity-v1"))},
                          {"devices", Json(std::move(profiles))}};
    identity.emplace("implementation_sha256", Json(digest(Json(identity).dump())));
    const auto data = Json(std::move(identity)).dump();
    require(data.size() <= 65536, "winding identity too long");
    unsigned char length[4];
    for (std::size_t i = 0; i < 4; ++i) length[i] = static_cast<unsigned char>(data.size() >> (8*i));
    Host host;
    host.send(length, sizeof length);
    host.send(data.data(), data.size());
    return 0;
}

// Optional biases, skips and residual scales affect inference too. Compare
// parameter names and shapes in both directions without copying tensor data.
bool surface_uses_ema(const Checkpoint& checkpoint) {
    const auto& tensors = checkpoint.tensors;
    const std::string raw = "model/", ema = "ema_model/";
    const auto present = [&](const std::string& group) {
        const auto it = tensors.lower_bound(group);
        return it != tensors.end() && it->first.starts_with(group);
    };
    if (!present(ema)) return false;
    if (!present(raw)) return true;
    for (const auto& [name, tensor] : tensors) {
        const bool averaged = name.starts_with(ema);
        if (!averaged && !name.starts_with(raw)) continue;
        const auto key = name.substr(averaged ? ema.size() : raw.size());
        if (!key.starts_with("backbone.") && !key.starts_with("decoder.") && !key.starts_with("heads.")) continue;
        const auto other = tensors.find((averaged ? raw : ema) + key);
        if (other == tensors.end() || other->second.shape != tensor.shape)
            throw std::runtime_error("winding-surface v2 model/EMA mismatch for " + key);
    }
    return true;
}

struct WindingMaps {
    Tensor band, normal, phase, embedding;
};

struct Winding {
    std::unique_ptr<Backend> backend, fine;  // `fine` is the float32 backend of the phase refinement
    std::unique_ptr<SurfaceNet> second;
    std::size_t channels = 0;                // embedding channels

    quant::RuntimeProfile quantization;
    quant::OutputAdapter adapter;
    Winding(const std::string& device, const std::string& path, const std::string& engine = "eager",
            const std::string* expected = nullptr, bool reference = false) {
        WindingBackend selected(device, reference);
        if (expected) {
            require(selected.profile(device, engine).at("profile_sha256").str() == *expected,
                    "winding backend differs from the requested profile");
        }
        quantization = std::move(selected.quantization);
        backend = std::move(selected.backend);
        const auto& precision = selected.precision;
        const auto [checkpoint, averaged, grid, turns] = read_surface_checkpoint(path);
        const auto input = selected.input;
        const bool v3 = checkpoint.sha256 == SURFACE_V3;
        require(v3 == (input == quant::SurfaceInput::zscore_nonzero), "winding checkpoint profile changed");
        const auto* name = v3 ? "winding-surface v3" : "winding-surface v2";
        require(!quantization || averaged, "precision profile requires winding-surface V2 EMA");
        {
            // The published inference code loads the averaged weights.
            auto weights = below(checkpoint, averaged ? "ema_model/" : "model/");
            const auto scale = quant::input_name(input);
            if (quantization) {
                quantization.check(precision, layout(), backend->describe());
                adapter = quant::OutputAdapter(quantization.json);
                quant::install(*backend, weights, quantization.json, "winding", device, quantization.side,
                               checkpoint.sha256, quantization.accelerate);
                log_msg(LogLevel::info, "nn.serve", "Winding precision profile " + quantization.sha);
            }
            if (precision == "bf16" || layout() == "last") fine = make_backend(device, "fp32", "first");
            second = std::make_unique<SurfaceNet>(Loader(*backend, weights, name),
                                                  fine ? *fine : *backend, weights, grid, turns, input);
            log_msg(LogLevel::info, "nn.serve",
                    std::string("sprezzatura-nn: ") + name + ", phasor lattice " + std::to_string(grid) +
                    ", " + scale + " input, " + backend->describe());
        }
    }

    // The surface model takes cubes.
    std::array<std::size_t, 3> padded(std::array<std::size_t, 3> shape) const {
        const std::size_t step = second->multiple();
        const std::size_t side = std::max(second->least(), (std::max({shape[0], shape[1], shape[2]})+step-1)/step*step);
        return {side, side, side};
    }
    // Zero-pad each window as in the published surface model.
    void pad(const std::uint8_t* ct, std::array<std::size_t, 3> shape, std::array<std::size_t, 3> size,
             std::uint8_t* out) const {
        std::fill(out, out+size[0]*size[1]*size[2], std::uint8_t(0));
        for (std::size_t z = 0; z < shape[0]; ++z)
            for (std::size_t y = 0; y < shape[1]; ++y) {
                const auto* row = ct + (z*shape[1] + y)*shape[2];
                auto* target = out + (z*size[1]+y)*size[2];
                std::copy(row, row+shape[2], target);
            }
    }
    // Band logits, normal, phase and embedding of a batch of padded windows.
    WindingMaps maps(const Tensor& ct) const {
        auto found = second->forward(ct);
        WindingMaps out;
        out.normal = backend->orientation_normal(found.orientation);
        out.band = std::move(found.band);
        out.phase = std::move(found.phase);
        adapter.apply(*backend, out.band, out.phase);
        out.embedding.shape = {ct.shape.n, 0, ct.shape.d, ct.shape.h, ct.shape.w};
        return out;
    }
};

int winding(const std::vector<std::string>& a) {
    require((a.size() == 10 || a.size() == 11) && a[4] == "--stream",
            "usage: winding-surface DEVICE CHECKPOINT STAGE --stream RATIO SPACING_UM INVALID BATCH ENGINE [PROFILE_SHA256]");
    const std::size_t ratio = whole(a[5], 1, 64, "invalid winding stream options");
    const std::size_t batch = whole(a[8], 1, 64, "invalid winding stream options");
    require(a[9] == "eager" || a[9] == "compile", "invalid winding stream options");
    char* end = nullptr;
    const double spacing = std::strtod(a[6].c_str(), &end);
    require(end != a[6].c_str() && !*end && std::isfinite(spacing) && spacing > 0, "invalid winding stream options");
    const int invalid = a[7] == "none" ? -1 : int(whole(a[7], 0, 255, "invalid winding stream options"));
    const Winding model(a[1], a[2], a[9], a.size() == 11 ? &a[10] : nullptr);
    const auto& backend = model.backend;
    const bool tune = adaptive(a[1]);
    std::map<std::array<std::size_t,3>,BatchControl> controls;
    std::unique_ptr<Winding> reference;
    require(!model.quantization || batch == 1, "profiled Winding requires batch one");
    const auto weights = [&](const std::array<std::size_t, 3>& shape) -> const std::vector<float>& {
        if (model.quantization.overlap_power == 1) return feather(shape, ratio);
        static std::mutex tapered_mutex;
        static std::map<std::array<std::size_t, 5>, std::vector<float>> tapered_cache;
        const std::array<std::size_t, 5> key{shape[0], shape[1], shape[2], ratio, model.quantization.overlap_power};
        std::lock_guard lock(tapered_mutex);
        if (const auto it = tapered_cache.find(key); it != tapered_cache.end()) return it->second;
        auto result = feather(shape, ratio);
        model.quantization.taper(result);
        return tapered_cache.emplace(key, std::move(result)).first->second;
    };
    std::map<std::array<std::size_t, 5>, std::vector<std::uint8_t>> air_cache;
    const auto air_archive = [&](const std::array<std::size_t, 3>& shape) -> const std::vector<std::uint8_t>& {
        const std::array<std::size_t, 5> key{shape[0], shape[1], shape[2], ratio, model.channels};
        if (const auto it = air_cache.find(key); it != air_cache.end()) return it->second;
        WindingNodes empty;
        std::size_t nodes = 1;
        for (std::size_t k = 0; k < 3; ++k) nodes *= empty.nodes[k] = (shape[k]+ratio-1)/ratio;
        empty.channels = model.channels;
        empty.surface_prob.assign(nodes, 0);
        empty.phase.assign(nodes, 0);
        empty.normal_xyz.assign(3*nodes, 0);
        empty.grad_phi_xyz.assign(3*nodes, 0);
        empty.embedding.assign(nodes*empty.channels, 0);
        return air_cache.emplace(key, archive(empty, weights(shape))).first->second;
    };
    Host host;
    Stages stages(*backend, {"receive", "network", "reduce", "reply"});
    host.send("R", 1);
    struct Request {
        std::array<std::size_t, 3> shape;
        bool air;
        std::vector<std::uint8_t> ct;
    };
    unsigned char head[5];
    while (host.receive(head, 1, true)) {
        stages.start();
        host.receive(head+1, 4);
        const std::size_t count = std::size_t(head[1]) | (std::size_t(head[2]) << 8) |
                                  (std::size_t(head[3]) << 16) | (std::size_t(head[4]) << 24);
        require(head[0] == 'B' && count >= 1 && count <= batch, "invalid stream request");
        std::vector<Request> windows(count);
        for (auto& w : windows) {
            unsigned char raw[16];
            host.receive(raw, 16);
            std::uint32_t values[4];
            for (int i = 0; i < 4; ++i)
                values[i] = std::uint32_t(raw[4*i]) | (std::uint32_t(raw[4*i+1]) << 8) |
                            (std::uint32_t(raw[4*i+2]) << 16) | (std::uint32_t(raw[4*i+3]) << 24);
            for (std::size_t i = 0; i < 3; ++i) {
                require(values[i] >= 2 && values[i] <= 1024, "invalid winding window");
                w.shape[i] = values[i];
            }
            require(values[3] <= 1, "invalid winding window");
            w.air = values[3];
            w.ct.resize(w.shape[0]*w.shape[1]*w.shape[2]);
            host.receive(w.ct.data(), w.ct.size());
        }
        stages.mark("receive");
        std::vector<std::vector<std::uint8_t>> replies(count);
        for (std::size_t i = 0; i < count; ++i)
            if (windows[i].air) replies[i] = air_archive(windows[i].shape);
        // Windows with one network input size run as one batch.
        std::vector<bool> done(count, false);
        for (std::size_t first = 0; first < count; ++first) {
            if (done[first] || windows[first].air) continue;
            const auto padded = model.padded(windows[first].shape);
            const std::size_t voxels = padded[0]*padded[1]*padded[2];
            std::vector<std::size_t> group;
            for (std::size_t i = first; i < count; ++i)
                if (!done[i] && !windows[i].air && model.padded(windows[i].shape) == padded) {
                    group.push_back(i);
                    done[i] = true;
                }
            auto predict = [&](std::size_t offset, std::size_t length) {
                std::vector<std::uint8_t> bytes(length*voxels);
                for (std::size_t g = 0; g < length; ++g)
                    model.pad(windows[group[offset+g]].ct.data(), windows[group[offset+g]].shape, padded, bytes.data() + g*voxels);
                require(!model.quantization || padded[0] == model.quantization.side,
                        "Winding padded side differs from precision profile");
                auto ct_dev = backend->bytes({length, 1, padded[0], padded[1], padded[2]}, bytes.data());
                auto maps = model.maps(ct_dev);
                const auto& policy = model.quantization;
                WindingMaps clean;
                const auto ensure_clean = [&] {
                    if (!reference) reference = std::make_unique<Winding>(a[1], a[2], a[9], nullptr, true);
                    clean = reference->maps(reference->backend->bytes({1, 1, padded[0], padded[1], padded[2]}, bytes.data()));
                    reference->backend->wait();
                };
                if (policy.dual_pass()) {
                    require(padded == windows[group[offset]].shape, "dual pass requires a full-sized Winding window");
                    ensure_clean();
                    const auto restore = [&](Tensor& dst, const Tensor& src, bool phase) {
                        if (!phase && !policy.reference_border) return;
                        auto data = backend->download(dst);
                        policy.restore(data, reference->backend->download(src), phase);
                        dst = backend->exact(dst.shape, data.data());
                    };
                    restore(maps.phase, clean.phase, true);
                    restore(maps.normal, clean.normal, false);
                    restore(maps.band, clean.band, false);
                    log_msg(LogLevel::info, "nn.serve", "Winding protected BF16 pass");
                }
                const auto retry = [&] {
                    if (!model.quantization.adaptive) return false;
                    const auto normals = backend->download(maps.normal);
                    for (float v : normals) if (!std::isfinite(v)) return true;
                    return model.quantization.fallback(backend->download(maps.band), backend->download(maps.phase));
                };
                if (retry()) {
                    if (!policy.dual_pass()) ensure_clean();
                    maps = std::move(clean);
                    log_msg(LogLevel::warn, "nn.serve", "Winding adaptive BF16 retry");
                }
                stages.mark("network");
                // Overlap CPU NPZ encoding of window g with GPU winding_nodes of window g+1.
                std::future<void> pack_prev;
                for (std::size_t g = 0; g < length; ++g) {
                    const auto& window = windows[group[offset+g]];
                    const Tensor* resident_ct = (padded == window.shape) ? &ct_dev : nullptr;
                    auto nodes = backend->winding_nodes_resident(maps.band, maps.normal, maps.phase, maps.embedding, g,
                                                                 window.shape, window.ct.data(), resident_ct, ratio, spacing, invalid);
                    require(nodes.finite, "winding-surface returned nonfinite predictions");
                    if (pack_prev.valid()) pack_prev.get();
                    const std::size_t dst_idx = group[offset+g];
                    const auto& w_ref = weights(window.shape);
                    if (g + 1 < length) {
                        pack_prev = std::async(std::launch::async,
                            [&replies, dst_idx, n = std::move(nodes), &w_ref]() mutable {
                                replies[dst_idx] = archive(n, w_ref);
                            });
                    } else {
                        replies[dst_idx] = archive(nodes, w_ref);
                    }
                }
                if (pack_prev.valid()) pack_prev.get();
                stages.mark("reduce");
            };
            if (tune) controls[padded].process(group.size(),batch,predict,device_memory);
            else predict(0,group.size());
        }
        host.send("Y", 1);
        for (const auto& reply : replies) {
            unsigned char length[8];
            for (int i = 0; i < 8; ++i) length[i] = (unsigned char)(std::uint64_t(reply.size()) >> (8*i));
            host.send(length, 8);
            host.send(reply.data(), reply.size());
        }
        ++stages.batches;
        stages.windows += count;
        stages.mark("reply");
    }
    stages.write(a[3]);
    return 0;
}

// Model maps of uint8 cubes of side SIDE on stdin. For each cube, float32 on stdout: the band
// logits, the five orientation channels, the phase and the half-resolution aligned phase.
// A tool to compare the surface model with the published implementation.
int surface_maps(const std::vector<std::string>& a) {
    require(a.size() == 4, "usage: surface-maps DEVICE CHECKPOINT SIDE");
    const std::size_t side = whole(a[3], 8, 1024, "invalid side");
    const Winding model(a[1], a[2]);
    require(!model.quantization || (side == model.quantization.side && !model.quantization.adaptive && !model.quantization.dual_pass()),
            "surface-maps requires matching side and a fixed profile");
    require(bool(model.second), "surface-maps needs a winding-surface checkpoint");
    std::vector<std::uint8_t> ct(side*side*side);
    while (std::cin.read(reinterpret_cast<char*>(ct.data()), std::streamsize(ct.size()))) {
        auto maps = model.second->forward(model.backend->bytes({1, 1, side, side, side}, ct.data()));
        model.adapter.apply(*model.backend, maps.band, maps.phase);
        for (const Tensor* map : {&maps.band, &maps.orientation, &maps.phase, &maps.coarse}) {
            const auto values = model.backend->download(*map);
            std::cout.write(reinterpret_cast<const char*>(values.data()), std::streamsize(values.size()*4));
        }
    }
    require(std::cin.gcount() == 0, "short input");
    std::cout.flush();
    return 0;
}

// Ridge nodes of float32 probabilities [2, W, W, W] on stdin; for each family a
// uint32 count and the nodes on stdout. A tool to compare backends.
int ridge(const std::vector<std::string>& a) {
    require(a.size() == 4, "usage: ridge DEVICE WIDTH BORDER");
    const std::size_t width = whole(a[2], 16, 1024, "invalid width"), border = whole(a[3], 8, 511, "invalid border");
    std::vector<float> values(2*width*width*width);
    std::cin.read(reinterpret_cast<char*>(values.data()), std::streamsize(values.size()*4));
    require(std::size_t(std::cin.gcount()) == values.size()*4, "short input");
    auto backend = make_backend(a[1], "fp32", "first");
    const auto p = backend->upload({1, 2, width, width, width}, values.data());
    if (a[0] == "ridge-risk") {
        for (float v : values) require(v >= 0 && v <= 1, "invalid ridge probability");
        double risk = 0;
        backend->ridge_nodes(p, 0, border, {.margin_risk = &risk});
        std::cout << std::fixed << std::setprecision(6) << risk << '\n';
        return 0;
    }
    for (const auto& nodes : backend->ridge_nodes(p, 0, border, {})) {
        require(nodes.size() <= std::numeric_limits<std::uint32_t>::max(), "too many ridge nodes");
        const auto n = std::uint32_t(nodes.size());
        std::cout.write(reinterpret_cast<const char*>(&n), 4);
        std::cout.write(reinterpret_cast<const char*>(nodes.data()), std::streamsize(nodes.size()*sizeof(flow::RidgeNode)));
    }
    return 0;
}

int inspect(const std::vector<std::string>& a) {
    require(a.size() == 2, "usage: inspect CHECKPOINT");
    const auto checkpoint = read_checkpoint(a[1], [](const std::string&) { return true; });
    std::cout << "sha256 " << checkpoint.sha256 << '\n';
    for (const auto& [name, array] : checkpoint.tensors) {
        std::cout << name;
        for (const auto n : array.shape) std::cout << ' ' << n;
        std::cout << '\n';
    }
    for (const auto& [name, value] : checkpoint.scalars)
        std::cout << name << " = " << (value.size() > 80 ? value.substr(0, 80) + "..." : value) << '\n';
    return 0;
}

} // namespace

FibreCheckpoint read_fibre_checkpoint(const std::string& path) {
    auto checkpoint = read_checkpoint(path, [](const std::string& name) {
        return (name.starts_with("fibre_unet/") || name.starts_with("network_weights/")) &&
               name.find(".all_modules.") == std::string::npos;
    }, trust);
    bool has_fibre_unet = false, has_network_weights = false;
    for (const auto& [name, _] : checkpoint.tensors) {
        if (name.starts_with("fibre_unet/")) has_fibre_unet = true;
        else if (name.starts_with("network_weights/")) has_network_weights = true;
    }
    require(has_fibre_unet != has_network_weights,
            has_fibre_unet ? "ambiguous fibre checkpoint with both fibre_unet and network_weights tensors"
                           : "expected explicit fibre_unet or network_weights tensors");
    return {std::move(checkpoint), has_fibre_unet ? "fibre_unet/" : "network_weights/"};
}

SurfaceCheckpoint read_surface_checkpoint(const std::string& path) {
    auto checkpoint = read_checkpoint(path, [](const std::string& name) {
        return (name.starts_with("model/") || name.starts_with("ema_model/")) &&
               name.find(".all_modules.") == std::string::npos;
    }, trust);
    require(checkpoint.tensors.contains("ema_model/heads.Q.0.weight") ||
            checkpoint.tensors.contains("model/heads.Q.0.weight"), "expected winding-surface v2 orientation head");
    const bool averaged = surface_uses_ema(checkpoint);
    const auto record = [&](const char* name, const char* otherwise) {
        const auto it = checkpoint.scalars.find(std::string("cfg/") + name);
        return it == checkpoint.scalars.end() ? std::string(otherwise) : it->second;
    };
    if (checkpoint.sha256 == SURFACE_V3) {
        require(averaged && record("ct_norm", "") == "zscore_nonzero", "expected WSM v3 EMA and zscore_nonzero");
    } else {
        require(!checkpoint.scalars.contains("cfg/ct_norm") && !checkpoint.nonscalar_config.contains("cfg/ct_norm"),
                "unsupported winding checkpoint ct_norm");
    }
    require(record("decoder_96_only", "false") == "false" && record("vit_attention_mode", "full") == "full",
            "this variant of winding-surface v2 is not supported");
    const auto grid = whole(record("pooled_phasor_grid", "0"), 4, 64, "the checkpoint has no pooled phasor head");
    require(!checkpoint.nonscalar_config.contains("cfg/pooled_phasor_max_turns"), "invalid phasor record");
    const auto text = record("pooled_phasor_max_turns", "0.55");
    double turns = 0;
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, turns);
    require(parsed.ec == std::errc{} && parsed.ptr == end && turns > 0 && turns <= 8 &&
            static_cast<float>(turns) > 0, "invalid phasor record");
    return {std::move(checkpoint), averaged, grid, static_cast<float>(turns)};
}

void authenticate_checkpoint(const std::string& sha256) {
    require(sha256 != RETIRED_WINDING && sha256 != RETIRED_SURFACE,
            "retired checkpoint");
    const char* named = std::getenv("SPREZZATURA_NN_CHECKPOINT_SHA256");
    require(named && *named && sha256 == named, "checkpoint SHA-256 mismatch; refusing to load");
}

int command(const std::vector<std::string>& args) {
    require(!args.empty(), "usage: sprezzatura-nn fibre-unet|winding-surface|inspect|surface-maps|selftest ...");
    static_assert(sizeof(flow::RidgeNode) == 40);
    if (args[0] == "fibre-unet") return fibres(args);
    if (args[0] == "--winding-identity") return winding_identity(args);
    if (args[0] == "winding-surface") return winding(args);
    if (args[0] == "inspect") return inspect(args);
    if (args[0] == "ridge" || args[0] == "ridge-risk") return ridge(args);
    if (args[0] == "surface-maps") return surface_maps(args);
    if (args[0] == "selftest") {
        require(args.size() >= 2 && args.size() <= 4, "usage: selftest DEVICE [fp32|bf16] [first|last]");
        return selftest(args[1], args.size() > 2 ? args[2] : "fp32", args.size() > 3 ? args[3] : "first");
    }
    throw std::runtime_error("unknown command " + args[0]);
}

} // namespace wf::nn
