#include "trace_models.hpp"
#include "trace_gather.hpp"
#include "trace_rotations.hpp"

#include "fiber9_graph.hpp"
#include "qual.hpp"
#include "serve.hpp"

#include <openssl/evp.h>
#include <algorithm>
#include <bit>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <string_view>
#include <utility>

namespace f9trace {
namespace {
namespace nn = wf::nn;
using nn::fiber9::require;
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4 &&
              std::numeric_limits<float>::is_iec559);

// Check the exact bytes passed to the parser / graph, even on a mounted drive.
std::string verified(const std::filesystem::path& path, std::size_t limit, std::string_view expected) {
    require(std::filesystem::is_regular_file(path), "missing regular file " + path.string());
    const auto size = std::filesystem::file_size(path);
    require(size && size <= limit, "invalid file size for " + path.string());
    std::string bytes(std::size_t(size), '\0');
    std::ifstream file(path, std::ios::binary);
    require(file.read(bytes.data(), std::streamsize(size)) && file.peek() == std::char_traits<char>::eof(),
            "incomplete or changing file " + path.string());
    unsigned char hash[EVP_MAX_MD_SIZE];
    unsigned length = 0;
    require(EVP_Digest(bytes.data(), bytes.size(), hash, &length, EVP_sha256(), nullptr) == 1 &&
            length == 32, "SHA256 unavailable");
    constexpr char digits[] = "0123456789abcdef";
    std::string actual;
    for (unsigned i = 0; i < length; ++i) {
        actual += digits[hash[i] >> 4];
        actual += digits[hash[i] & 15];
    }
    require(actual == expected, "SHA256 mismatch for " + path.filename().string());
    return bytes;
}

// Fiber9Q uses the population standard deviation of the entire context
// (fiber9/data.py and v2_eval.py). Accumulate integer moments exactly.
std::vector<float> normalize(std::span<const std::uint8_t> ct) {
    std::uint64_t sum = 0, squares = 0;
    for (const auto v : ct) {
        sum += v;
        squares += unsigned(v)*v;
    }
    const double mean = double(sum)/double(ct.size());
    const double variance = double(squares)/double(ct.size()) - mean*mean;
    const float scale = float(std::sqrt(std::max(100., variance)));
    std::vector<float> x(ct.size());
    for (std::size_t i = 0; i < ct.size(); ++i) x[i] = (float(ct[i])-float(mean))/scale;
    return x;
}
auto detect(nn::Backend& backend, const nn::Tensor& p, std::size_t border, float min_strength) {
    // Use the backend's finite check so invalid probabilities cannot silently
    // become an empty trace. The pooled bytes are discarded, never traced.
    std::vector<std::uint8_t> pooled;
    require(backend.fibre_bytes(p, border, false, pooled), "nonfinite probabilities");
    nn::RidgeMeasure options;
    options.min_strength = min_strength;
    // Hold the 16-voxel baseline's radius (12) fixed across the halo sweep.
    options.full_slab = border < 16;
    auto nodes = backend.ridge_nodes(p, 0, border, options);
    for (const auto& family : nodes) {
        for (const auto& node : family) {
            const auto finite = [](float v) { return std::isfinite(v); };
            require(std::ranges::all_of(node.position, finite) && std::ranges::all_of(node.direction, finite) &&
                    std::ranges::all_of(node.normal, finite) && finite(node.strength), "nonfinite ridge node");
        }
    }
    return nodes;
}

auto measure_tile(nn::Backend& backend, bool gpu, const nn::Tensor& raw, int border,
                  int milli, float min_strength) {
    auto calibrated = raw;
    if (milli!=1000) {
        calibrated = backend.cast_copy(raw,false);
        auto* p = static_cast<float*>(calibrated.data.get());
        const auto volume = raw.shape.count()/2;
        if (gpu) {
#ifdef WF_NN_CUDA
            temper_gpu(p,volume,milli);
#else
            throw std::runtime_error("CUDA unavailable for presence transform");
#endif
        } else {
            for (std::size_t i=0; i<volume; ++i) temper_presence(p[i],p[i+volume],milli);
        }
    }
    return detect(backend,calibrated,std::size_t(border),min_strength);
}
} // namespace

struct Replay::Impl {
    struct Slot {
        std::size_t index = 0;
        nn::Tensor raw;
    };
    std::unique_ptr<nn::Backend> backend;
    bool gpu;
    std::size_t side;
    std::string path;
    std::size_t windows = 0;
    std::vector<Slot> slots;

    Impl(const std::string& device, int width) : gpu(device!="cpu"), side(std::size_t(width)) {
        require(std::fegetround()==FE_TONEAREST,"round-to-nearest required");
        require(width>16 && width<=384 && width%2==0,"invalid replay side");
        backend = nn::make_backend(device=="cuda" ? "cuda:0" : device,"bf16","last");
    }

    // Retain the current input on the backend, capped at 2 GiB. Larger
    // inputs stream through the same slots without changing visit order.
    const nn::Tensor& load(const std::string& file, std::size_t total, std::size_t index) {
        const auto volume = side*side*side, bytes = volume*2*sizeof(float);
        require(index<total,"invalid replay tile index");
        if (path!=file || windows!=total) {
            require(std::filesystem::is_regular_file(file) && std::filesystem::file_size(file)==total*bytes,
                    "incorrect raw tile cache size");
            path = file;
            windows = total;
            slots.clear();
            slots.resize(std::min(total,(std::size_t(2)<<30)/bytes));
        }
        auto& slot = slots[index%slots.size()];
        if (!slot.raw.data || slot.index!=index) {
            std::vector<float> data(2*volume);
            std::ifstream input(path,std::ios::binary);
            input.seekg(std::streamoff(index*bytes));
            input.read(reinterpret_cast<char*>(data.data()),std::streamsize(bytes));
            require(bool(input),"truncated raw tile cache");
            check_presence(data,volume);
            slot.raw = backend->exact({1,2,side,side,side},data.data());
            slot.index = index;
        }
        return slot.raw;
    }
};

Replay::Replay(const std::string& device, int side) : impl_(std::make_unique<Impl>(device,side)) {}
Replay::~Replay() = default;
std::size_t Replay::pool_peak_bytes() const { return impl_->backend->pool_peak_bytes(); }

std::array<std::vector<wf::flow::RidgeNode>, 2> Replay::predict(
    const std::string& path, std::size_t windows, std::size_t index,
    int border, int milli, float min_strength, double& ridge_s) {
    using Clock = std::chrono::steady_clock;
    require(border>=8 && std::size_t(border)<impl_->side/2,"invalid replay border");
    require(milli>0 && min_strength>=0 && min_strength<=1,"invalid replay settings");
    const auto& raw = impl_->load(path,windows,index);
    auto& backend = *impl_->backend;
    backend.wait();
    const auto start = Clock::now();
    auto nodes = measure_tile(backend,impl_->gpu,raw,border,milli,min_strength);
    backend.wait();
    ridge_s += std::chrono::duration<double>(Clock::now()-start).count();
    return nodes;
}

struct Predictor::Impl {
    std::size_t side;
    bool gpu;
    std::unique_ptr<nn::Backend> backend;
    std::unique_ptr<nn::QualNet> qual;
    std::unique_ptr<nn::fiber9::Graph> fiber9;

    Impl(const std::string& device, const std::string& kind, const std::filesystem::path& path,
         const std::string& digest, const std::string& checkpoint_pin, int width) {
        require(std::fegetround() == FE_TONEAREST, "round-to-nearest required");
        require(width > 16 && width <= (kind == "qual" ? 320 : 384) && width%2 == 0, "invalid trace tile side");
        side = std::size_t(width);
        gpu = device != "cpu";
        require(checkpoint_pin.size() == 64 &&
                checkpoint_pin.find_first_not_of("0123456789abcdef") == std::string::npos,
                "expected lowercase checkpoint SHA256");
        backend = nn::make_backend(device == "cuda" ? "cuda:0" : device, "bf16", "last");
        if (kind == "qual") {
            require(digest == nn::QUAL_SHA256 && checkpoint_pin == nn::QUAL_SHA256,
                    "expected published Qual V2 checkpoint SHA256");
            auto ckpt = nn::read_checkpoint(path, [](const std::string& name) {
                return name.starts_with("network_weights/") && name.find(".all_modules.") == std::string::npos;
            });
            require(ckpt.sha256 == nn::QUAL_SHA256, "Qual V2 checkpoint SHA256 mismatch");
            std::map<std::string, nn::Array> weights;
            for (auto& [key, value] : ckpt.tensors)
                weights.emplace(key.substr(std::string_view("network_weights/").size()), std::move(value));
            qual = std::make_unique<nn::QualNet>(*backend, weights);
            for (const auto stride : qual->multiple())
                require(side%stride == 0, "tile side incompatible with Qual V2 strides");
        } else {
            require(kind == "fiber9q", "expected qual or fiber9q");
            const auto m = wf::flow::parse_json(verified(path, 16u << 20, digest));
            require(m.at("schema").str() == "fiber9q-v1" && m.at("model").str() == "fiber9q" &&
                    m.at("voxel_size_um").number() == 9 && m.at("batch").size_value() == 1 &&
                    m.at("side").size_value() == side && m.at("profile").object().empty(),
                    "expected a batch-one BF16 Fiber9Q 9um export matching the tile side");
            require(m.at("checkpoint_sha256").str() == checkpoint_pin, "Fiber9Q checkpoint SHA256 mismatch");
            const auto data = verified(path.parent_path()/"weights.bin", 1u << 30, m.at("weights_sha256").str());
            fiber9 = std::make_unique<nn::fiber9::Graph>(*backend, m, data, device != "cpu", true);
        }
    }

    nn::Tensor infer(std::span<const std::uint8_t> ct, nn::Tensor* full) {
        require(ct.size() == side*side*side, "incorrect CT tile size");
        if (qual) {
            // Preserve the official Qual V2 worker's standardisation and
            // four-class softmax denominator (including the fourth class).
            auto x = backend->bytes({1, 1, side, side, side}, ct.data());
            backend->standardise(x, 10);
            auto logits = qual->forward(x);
            require(logits.shape.c == 4, "expected four Qual V2 classes");
            return backend->fibre_probabilities(logits);
        }
        auto x = backend->upload(fiber9->input, normalize(ct).data());
        auto logits = fiber9->forward(std::move(x), nullptr);
        // Only channels 0:3 encode presence. One contiguous NCDHW sample
        // allows taking this prefix as a view without a CUDA copy.
        require(logits.shape == nn::Shape{1, 16, side, side, side} && !logits.half && !logits.last,
                "unexpected Fiber9Q projection layout");
        if (full) *full = logits;
        logits.shape.c = 3;
        return backend->fibre_probabilities(logits);
    }
};

Predictor::Predictor(std::string device, std::string kind, std::string path, std::string digest,
                     std::string checkpoint_pin, int side)
    : impl_(std::make_unique<Impl>(device, kind, path, digest, checkpoint_pin, side)) {}

Predictor::~Predictor() = default;
std::string Predictor::describe() const { return impl_->backend->describe(); }
std::size_t Predictor::pool_peak_bytes() const {
#ifdef WF_NN_CUDA
    return impl_->backend->pool_peak_bytes();
#else
    return 0;
#endif
}

std::vector<float> Predictor::probabilities(std::span<const std::uint8_t> ct) {
    auto p = impl_->infer(ct,nullptr);
    const auto side = impl_->side;
    require(p.shape == nn::Shape{1, 2, side, side, side} && !p.half && !p.last, "invalid presence layout");
    auto result = impl_->backend->download(p);
    check_presence(result,ct.size());
    return result;
}

std::array<std::vector<wf::flow::RidgeNode>, 2> Predictor::predict(std::span<const std::uint8_t> ct, int border,
                                                                  double* network_s, float min_strength,
                                                                  AuxRows* aux, bool tta) {
    using Clock = std::chrono::steady_clock;
    require(border >= 8 && std::size_t(border) < impl_->side/2, "invalid ridge border");
    require(!tta || (!aux && !impl_->qual), "rotations require Fiber9Q presence alone");
    require(!aux || !impl_->qual, "Qual has no auxiliary outputs");
    require(min_strength >= 0 && min_strength <= 1, "invalid minimum ridge strength");
    if (network_s) impl_->backend->wait();
    const auto start = network_s ? Clock::now() : Clock::time_point{};
    nn::Tensor full, p;
    if (tta) {
        const auto side = impl_->side;
        const auto maps = average_xy(ct,side,[this](auto view) { return probabilities(view); });
        p = impl_->backend->exact({1,2,side,side,side},maps.data());
    } else {
        p = impl_->infer(ct,aux ? &full : nullptr);
    }
    if (network_s) {
        impl_->backend->wait();
        *network_s += std::chrono::duration<double>(Clock::now()-start).count();
    }
    auto nodes = detect(*impl_->backend,p,std::size_t(border),min_strength);
    if (aux) *aux = gather_aux(impl_->gpu ? impl_->backend.get() : nullptr,full,std::move(p),nodes);
    if (network_s) impl_->backend->wait();
    return nodes;
}

SweepTile Predictor::sweep(std::span<const std::uint8_t> ct, int border) {
    using Clock = std::chrono::steady_clock;
    const auto side = impl_->side;
    require(border>=8 && std::size_t(border)<side/2, "invalid ridge border");
    auto& backend = *impl_->backend;
    SweepTile out;
    backend.wait();
    const auto start = Clock::now();
    const auto raw = impl_->infer(ct,nullptr);
    require(raw.shape == nn::Shape{1,2,side,side,side} && !raw.half && !raw.last, "invalid presence layout");
    out.presence = backend.download(raw);
    check_presence(out.presence,ct.size());
    out.network_s = std::chrono::duration<double>(Clock::now()-start).count();
    for (std::size_t k=0; k<temperatures_milli.size(); ++k) {
        const auto t0 = Clock::now();
        const int milli = temperatures_milli[k];
        out.nodes[k] = measure_tile(backend,impl_->gpu,raw,border,milli,.25f);
        backend.wait();
        out.ridge_s[k] = std::chrono::duration<double>(Clock::now()-t0).count();
    }
    return out;
}

} // namespace f9trace
