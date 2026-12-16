#pragma once
#include "../tensor.hpp"
#include "surface_input.hpp"
#include "wf/json.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace wf::nn::quant {
using wf::flow::Json;
using Weights = std::map<std::string, Array>;

inline void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error("precision: " + why);
}

// Preserve the original weights and both experiments for paired comparisons.
inline bool legacy_target(const std::string& n, bool qual) {
    if (qual) return (n.starts_with("encoder.stages.") || n.starts_with("decoder.stages.")) &&
                     n.ends_with(".conv.weight");
    return n.starts_with("backbone.blocks.") && (n.ends_with(".attn.qkv.weight") ||
           n.ends_with(".mlp.fc1.weight") || n.ends_with(".mlp.fc2.weight"));
}

inline bool target(const std::string& n, bool qual) {
    if (legacy_target(n, qual)) return true;
    if (qual) return false;
    if (n.starts_with("backbone.blocks.")) return n.ends_with(".attn.proj.weight");
    if (n.starts_with("backbone.down_projection."))
        return n.ends_with(".conv.weight") || n.ends_with(".final_proj.weight");
    return n.starts_with("decoder.") && (n.ends_with(".0.weight") || n.ends_with(".first.weight") ||
           n.ends_with(".second.weight") || n.ends_with(".skip.weight"));
}

// Shape [output, input, ...kernel taps]. Reduce over output channels and taps.
inline std::vector<float> weight_maxima(const Array& w) {
    const auto out = w.shape.at(0), in = w.shape.at(1);
    require(out && in && w.data.size()%out == 0 && w.data.size()/out%in == 0, "bad weight shape");
    const auto taps = w.data.size()/out/in;
    std::vector<float> result(in);
    for (std::size_t o = 0; o < out; ++o) {
        for (std::size_t c = 0; c < in; ++c) {
            const auto p = w.data.data()+(o*in+c)*taps;
            for (std::size_t k = 0; k < taps; ++k) {
                if (!std::isfinite(p[k])) throw std::runtime_error("nonfinite weight");
                result[c] = std::max(result[c], std::abs(p[k]));
            }
        }
    }
    return result;
}

template<class T>
inline std::string numbers(const std::vector<T>& data) {
    std::ostringstream stream;
    stream << '[' << std::setprecision(std::numeric_limits<float>::max_digits10);
    bool first = true;
    for (auto v : data) {
        if (!first) stream << ',';
        stream << v;
        first = false;
    }
    stream << ']';
    return stream.str();
}

struct Observation {
    std::vector<float> input_max, weight_max;
    std::vector<std::size_t> shape;
    std::size_t params = 0, macs = 0, calls = 0, input_count = 0;
    std::vector<std::size_t> histogram = std::vector<std::size_t>(4096);
    double sum_squared = 0;
    float max_abs = 0;

    // Use one vote per window. The first window also covers small pilot studies.
    std::vector<double> window_ms;
    static double median_ms(std::vector<double> times) {
        require(!times.empty(), "missing calibration time");
        std::sort(times.begin(), times.end());
        return (times[(times.size()-1)/2]+times[times.size()/2])/2;
    }

    Tensor measure(Backend& b, const Layer& layer, const Tensor& x) {
        using Clock = std::chrono::steady_clock;
        const bool first = window_ms.empty();
        if (first) {
            // The first call can include cuDNN algorithm selection.
            const auto warmup = b.apply(layer, x);
            b.wait();
        }
        Tensor y;
        std::vector<double> times;
        for (int i = 0; i < (first ? 3 : 1); ++i) {
            y = {};
            b.wait();
            const auto start = Clock::now();
            y = b.apply(layer, x);
            b.wait();
            times.push_back(std::chrono::duration<double, std::milli>(Clock::now()-start).count());
        }
        window_ms.push_back(median_ms(times));
        return y;
    }

    void observe(const Shape& s, const std::vector<float>& values) {
        require(input_max.size() == s.c && values.size() == s.count(), "bad input shape");
        const auto v = s.voxels();
        for (std::size_t i = 0; i < s.n*s.c; ++i) {
            auto& maximum = input_max[i%s.c];
            for (std::size_t j = 0; j < v; ++j) {
                const float x = values[i*v+j];
                if (!std::isfinite(x)) throw std::runtime_error("nonfinite calibration input");
                maximum = std::max(maximum, std::abs(x));
                ++histogram[std::bit_cast<std::uint32_t>(std::abs(x)) >> 19];
                sum_squared += double(x)*x;
            }
            max_abs = std::max(max_abs, maximum);
        }
        ++calls;
        input_count += values.size();
    }
};

using Observations = std::map<std::string, Observation>;

inline std::shared_ptr<Observations> calibrate(Backend& b, const Weights& weights, bool qual) {
    auto stats = std::make_shared<Observations>();
    for (const auto& [key, w] : weights) {
        if (!target(key, qual)) continue;
        auto& layer = (*stats)[key.substr(0, key.size()-7)];
        layer.shape = w.shape;
        layer.params = w.data.size();
        layer.weight_max = weight_maxima(w);
        layer.input_max.resize(layer.weight_max.size());
    }
    require(stats->size() == (qual ? 74u : 77u), "unexpected calibration layer count");
    b.benchmark_dispatch = [stats, &b](const Layer& layer, const Tensor& x) {
        auto& entry = stats->at(layer.precision_name);
        entry.observe(x.shape, b.download(x));
        auto y = entry.measure(b, layer, x);
        entry.macs = y.shape.voxels()*entry.params;
        return y;
    };
    return stats;
}

inline std::string calibration_json(const Observations& stats, const std::string& model,
                                    const std::string& device, const std::string& backend,
                                    std::size_t side, const std::string& digest, std::size_t windows,
                                    SurfaceInput input = SurfaceInput::scaled) {
    using wf::flow::quote_json;
    std::ostringstream out;
    out << std::setprecision(10) << "{\"schema\":\"sprezzatura-calibration-v1\",\"model\":" << quote_json(model);
    if (model == "winding") out << ",\"surface_input\":" << quote_json(input_name(input));
    out << ",\"device\":" << quote_json(device) << ",\"backend\":" << quote_json(backend)
        << ",\"side\":" << side << ",\"checkpoint_sha256\":" << quote_json(digest)
        << ",\"windows\":" << windows << ",\"layers\":{";
    bool first = true;
    for (const auto& [key, e] : stats) {
        require(e.calls == windows && e.input_count > 0, "missing or repeated activation for " + key);
        require(e.window_ms.size() == windows, "missing or repeated timing for " + key);
        if (!first) out << ',';
        first = false;
        auto hist = e.histogram;
        while (!hist.empty() && hist.back() == 0) hist.pop_back();
        out << quote_json(key) << ":{\"input_max\":" << numbers(e.input_max)
            << ",\"input_histogram\":" << numbers(hist)
            << ",\"weight_max\":" << numbers(e.weight_max) << ",\"params\":" << e.params
            << ",\"cost_ms\":" << Observation::median_ms(e.window_ms) << ",\"cost_samples\":" << windows+2
            << ",\"macs\":" << e.macs << ",\"shape\":" << numbers(e.shape)
            << ",\"max_abs\":" << e.max_abs << ",\"rms\":" << std::sqrt(e.sum_squared/double(e.input_count))
            << ",\"elements\":" << e.input_count/windows << '}';
    }
    out << "}}\n";
    return out.str();
}
} // namespace wf::nn::quant
