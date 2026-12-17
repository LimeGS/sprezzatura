#pragma once

#include "surface_input.hpp"
#include "tensor.hpp"
#include "wf/json.hpp"

#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace wf::nn::quant {

// Optional bounded correction of Winding V2 band logits and phase before
// deriving gradients. Factors are distilled on calibration windows only.
// This experimental path includes a host round-trip on a CUDA backend.
class OutputAdapter {
    std::size_t side_ = 0;
    std::array<std::array<double, 2>, 5> matrix_{};

    static void check(bool ok) {
        if (!ok) throw std::runtime_error("invalid Winding output adapter");
    }
    static std::string digest(const std::string& text) {
        unsigned char raw[32];
        unsigned int size = 0;
        check(EVP_Digest(text.data(), text.size(), raw, &size, EVP_sha256(), nullptr) == 1 && size == 32);
        std::string result;
        for (const auto v : raw) {
            constexpr auto hex = "0123456789abcdef";
            result += hex[v >> 4];
            result += hex[v & 15];
        }
        return result;
    }

public:
    OutputAdapter() = default;
    explicit OutputAdapter(const flow::Json& profile) {
        if (!profile.has("output_adapter")) return;
        const auto& a = profile.at("output_adapter");
        side_ = profile.at("side").size_value();
        check(a.at("schema").str() == "winding-residual-v1" && profile.at("model").str() == "winding" &&
              profile_input(a) == profile_input(profile) &&
              side_ && side_ <= 512 && a.at("side").size_value() == side_ &&
              a.at("checkpoint_sha256").str() == profile.at("checkpoint_sha256").str() &&
              a.at("device").str() == profile.at("device").str() &&
              a.at("accelerate").boolean() == (profile.has("accelerate") && profile.at("accelerate").boolean()) &&
              a.at("fp32_qdq").boolean() == (profile.has("fp32_qdq") && profile.at("fp32_qdq").boolean()) &&
              !profile.at("layers").object().empty() &&
              a.at("layers_sha256").str() == digest(profile.at("layers").dump()));
        const auto& factors = a.at("factors").array();
        check(!factors.empty() && factors.size() <= 2);
        for (const auto& factor : factors) {
            const auto& u = factor.at("u").array();
            const auto& v = factor.at("v").array();
            const double scale = factor.at("scale").number();
            check(std::isfinite(scale) && scale >= 0 && scale <= 1 && u.size() == 5 && v.size() == 2);
            for (std::size_t i = 0; i < 5; ++i) {
                for (std::size_t j = 0; j < 2; ++j) {
                    const auto x = u[i].integer(), y = v[j].integer();
                    check(x >= -127 && x <= 127 && y >= -127 && y <= 127);
                    matrix_[i][j] += double(x*y)*scale;
                }
            }
        }
    }

    void apply(Backend& backend, Tensor& band, Tensor& phase) const {
        if (!side_) return;
        check(band.shape == Shape{1,1,side_,side_,side_} && band.shape == phase.shape);
        auto p = backend.download(band), t = backend.download(phase);
        for (std::size_t i = 0; i < p.size(); ++i) {
            const auto x = i%side_, y = i/side_%side_, z = i/side_/side_;
            const auto d = std::min({x, y, z, side_-1-x, side_-1-y, side_-1-z});
            const double angle = 6.283185307179586*double(t[i]);
            const double features[]{1., std::tanh(double(p[i])/3.), std::sin(angle), std::cos(angle),
                                    std::max(0., 1.-8.*double(d)/double(side_))};
            double a = 0, b = 0;
            for (std::size_t k = 0; k < 5; ++k) {
                a += features[k]*matrix_[k][0];
                b += features[k]*matrix_[k][1];
            }
            p[i] = float(double(p[i]) + .02*std::clamp(a, -1., 1.));
            t[i] = float(double(t[i]) + .005*std::clamp(b, -1., 1.));
        }
        band = backend.exact(band.shape, p.data());
        phase = backend.exact(phase.shape, t.data());
    }
};
} // namespace wf::nn::quant
