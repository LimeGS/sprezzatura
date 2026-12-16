#pragma once
#include "calibration.hpp"
#ifdef WF_NN_CUDA
#include "gpu.hpp"
#endif

#include <span>

namespace wf::nn::quant {

// Saturating round-to-nearest-even in the default floating-point environment.
inline float e4(float x) {
    x = std::clamp(x, -448.f, 448.f);
    const float step = std::ldexp(1.f, std::ilogb(std::max(std::abs(x), 0.015625f))-3);
    return std::nearbyint(x/step)*step;
}

inline float e2(float x) {
    const float step = std::abs(x) < 2 ? .5f : std::abs(x) < 4 ? 1.f : 2.f;
    return std::clamp(std::nearbyint(x/step)*step, -6.f, 6.f);
}

inline float peak(std::span<const float> a) {
    float m = 0;
    for (float x : a) {
        if (!std::isfinite(x)) throw std::runtime_error("nonfinite operand");
        m = std::max(m, std::abs(x));
    }
    return m;
}

inline void clip(std::span<float> a, float fraction) {
    if (fraction == 1) return;
    const float limit = peak(a)*fraction;
    for (float& x : a) x = std::clamp(x, -limit, limit);
}

inline void fp8(std::span<float> a) {
    const float scale = peak(a)/448.f;
    if (scale > 0) for (auto& x : a) x = scale*e4(x/scale);
}

// Rows are output channels (weights) or samples (activations).
// stride is kernel taps (weights) or voxels/tokens (activations).
inline void nvfp4(std::span<float> a, std::size_t rows, std::size_t channels, std::size_t stride) {
    require(channels && rows && stride && channels%16 == 0 &&
            a.size()/channels/stride == rows && a.size() == rows*channels*stride, "bad FP4 shape");
    const float global = peak(a)/(448.f*6);
    if (!global) return;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < channels; c += 16) {
            for (std::size_t t = 0; t < stride; ++t) {
                float* p = a.data() + (r*channels+c)*stride+t;
                float m = 0;
                for (std::size_t k = 0; k < 16; ++k) m = std::max(m, std::abs(p[k*stride]));
                const float s = global*e4(m/(6*global));
                for (std::size_t k = 0; k < 16; ++k) p[k*stride] = s ? s*e2(p[k*stride]/s) : 0.f;
            }
        }
    }
}

struct Policy {
    std::string weights, activations;
    float weight_clip = 1, activation_clip = 1;
    bool per_token = false;
    std::vector<float> smooth;
    std::shared_ptr<void> packed;
    std::size_t calls = 0, accelerated = 0;
};

inline void validate_identity(const Json& profile, const std::string& model, const std::string& device,
                              std::size_t side, const std::string& digest) {
    require(profile.at("model").str() == model && (model == "qual" || model == "winding"), "wrong model");
    require(profile.at("device").str() == device, "wrong device");
    require(profile.at("side").size_value() == side, "wrong side");
    require(profile.at("checkpoint_sha256").str() == digest, "wrong checkpoint");
}

inline Policy parse(const Json& spec, const Array& w) {
    Policy p;
    const auto format = [&](const char* key) {
        const auto& fmt = spec.at(key).str();
        require(fmt == "bf16" || fmt == "fp8" || fmt == "nvfp4", "bad precision " + fmt);
        if (fmt == "nvfp4") require(w.shape.at(1)%16 == 0, "NVFP4 needs groups of 16");
        return fmt;
    };
    const auto fraction = [&](const char* key) {
        const auto f = spec.has(key) ? spec.at(key).number() : 1.;
        require(f >= std::numeric_limits<float>::min() && f <= 1, "clip fraction outside (0,1]");
        return float(f);
    };
    p.weights = format("weights");
    p.activations = format("activations");
    p.weight_clip = fraction("weight_clip");
    p.activation_clip = fraction("activation_clip");
    require((p.weights != "bf16" || p.weight_clip == 1) && (p.activations != "bf16" || p.activation_clip == 1),
            "BF16 does not clip");
    if (spec.has("activation_scale")) {
        const auto& scale = spec.at("activation_scale").str();
        require(scale == "tensor" || (scale == "token" && p.activations == "fp8"), "bad activation scale");
        p.per_token = scale == "token";
    }
    if (spec.has("smoothquant_alpha") && !spec.at("smoothquant_alpha").is_null()) {
        const double alpha = spec.at("smoothquant_alpha").number();
        require(alpha >= 0 && alpha <= 1, "bad smoothing alpha");
        const auto& maxima = spec.at("input_max").array();
        require(maxima.size() == w.shape.at(1), "wrong calibration input width");
        const auto wm = weight_maxima(w);
        for (std::size_t c = 0; c < wm.size(); ++c) {
            const double m = maxima[c].number();
            require(m >= 0 && m <= std::numeric_limits<float>::max(), "bad input maximum");
            // Keep dormant channels at identity. Bound the diagonal to avoid extreme rescaling.
            const auto s = m && wm[c] ? std::pow(m, alpha)/std::pow(double(wm[c]), 1-alpha) : 1.;
            p.smooth.push_back(float(std::clamp(s, 1./4096, 4096.)));
        }
    }
    return p;
}

// Apply W <- W*S and X <- X/S to the reduction channels of an affine operation.
// Bias and all residual consumers of the original input keep their original values.
inline void rescale(std::span<float> values, const std::vector<float>& scale, std::size_t stride, bool inverse) {
    if (scale.empty()) return;
    require(stride && !values.empty() && values.size()%(scale.size()*stride) == 0, "wrong smooth dimensions");
    for (std::size_t i = 0; i < values.size()/stride; ++i) {
        const float s = scale[i%scale.size()];
        for (auto& v : values.subspan(i*stride, stride)) {
            v = inverse ? v/s : v*s;
            if (!std::isfinite(v)) throw std::runtime_error("overflow in SmoothQuant");
        }
    }
}

inline void emulate_weight(Array& w, const Policy& p) {
    if (p.weights == "bf16") return;
    const std::size_t rows = w.shape.at(0), width = w.data.size()/rows;
    for (std::size_t i = 0; i < rows; ++i) {
        std::span<float> row(w.data.data()+i*width, width);
        clip(row, p.weight_clip);
        if (p.weights == "fp8") fp8(row);
    }
    if (p.weights == "nvfp4") nvfp4(w.data, rows, w.shape.at(1), width/w.shape.at(1));
}

inline void emulate_input(std::span<float> a, const Shape& s, const Policy& p) {
    const auto v = s.voxels();
    require(a.size() == s.count() && (p.smooth.empty() || p.smooth.size() == s.c), "wrong activation shape");
    rescale(a, p.smooth, v, true);
    if (p.activations == "bf16") return;
    if (p.per_token) {
        std::vector<float> row(s.c);
        for (std::size_t n = 0; n < s.n; ++n) for (std::size_t j = 0; j < v; ++j) {
            auto* base = a.data()+n*s.c*v+j;
            for (std::size_t c = 0; c < s.c; ++c) row[c] = base[c*v];
            clip(row, p.activation_clip);
            fp8(row);
            for (std::size_t c = 0; c < s.c; ++c) base[c*v] = row[c];
        }
    } else {
        clip(a, p.activation_clip);
        if (p.activations == "fp8") fp8(a);
        else nvfp4(a, s.n, s.c, v);
    }
}

using Policies = std::map<std::string, Policy>;

// Install before network construction. The backend owns the callback and policy state.
inline std::shared_ptr<Policies> install(Backend& b, Weights& weights, const Json& profile, const std::string& model,
                                         const std::string& device, std::size_t side, const std::string& digest,
                                         bool accelerate = false) {
    validate_identity(profile, model, device, side, digest);
#ifndef WF_NN_CUDA
    require(!accelerate, "GPU acceleration unavailable in this build");
#endif
    require(!accelerate || device.starts_with("cuda:"), "GPU acceleration requires cuda:N");
    auto policies = std::make_shared<Policies>();
    for (const auto& [name, spec] : profile.at("layers").object()) {
        const auto key = name + ".weight";
        require(target(key, model == "qual") && weights.contains(key), "unknown layer " + name);
        policies->emplace(name, parse(spec, weights.at(key)));
    }
    for (auto& [name, p] : *policies) {
        auto& w = weights.at(name + ".weight");
        rescale(w.data, p.smooth, w.data.size()/w.shape.at(0)/w.shape.at(1), false);
#ifdef WF_NN_CUDA
        if (accelerate && !p.per_token && p.weights != "bf16" && p.weights == p.activations)
            p.packed = gpu::prepare(w, p.weights, p.weight_clip, p.activation_clip, p.smooth);
#endif
        emulate_weight(w, p);
    }
    b.benchmark_dispatch = [policies, &b](const Layer& layer, const Tensor& x) {
        auto it = policies->find(layer.precision_name);
        if (it == policies->end()) return b.apply(layer, x);
        auto& p = it->second;
        ++p.calls;
#ifdef WF_NN_CUDA
        if (p.packed) {
            auto y = gpu::apply(p.packed, layer, x);
            if (y.data) {
                ++p.accelerated;
                return y;
            }
        }
#endif
        if (p.activations == "bf16" && p.smooth.empty()) return b.apply(layer, x);
        auto values = b.download(x);
        emulate_input(values, x.shape, p);
        return b.apply(layer, b.upload(x.shape, values.data()));
    };
    return policies;
}
} // namespace wf::nn::quant
