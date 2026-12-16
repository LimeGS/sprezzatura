#pragma once

#include "wf/json.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace wf::nn::quant {

// Keep the bytes that were hashed and parsed inseparable throughout startup.
struct RuntimeProfile {
    flow::Json json;
    std::string sha;
    std::size_t side = 0, border = 0;
    bool accelerate = false, adaptive = false;
    double threshold = 0;

    explicit operator bool() const { return !sha.empty(); }

    template<class Hash>
    static RuntimeProfile load(Hash hash) {
        const auto* name = std::getenv("SPREZZATURA_NN_PRECISION_PROFILE");
        if (!name || !*name) return {};
        if (!std::filesystem::is_regular_file(name)) throw std::runtime_error("expected a precision profile file");
        const auto size = std::filesystem::file_size(name);
        if (size > 16*1024*1024) throw std::runtime_error("precision profile too large");
        std::string text(static_cast<std::size_t>(size), '\0');
        std::ifstream file(name, std::ios::binary);
        if (!file.read(text.data(), std::streamsize(size)) || file.peek() != EOF)
            throw std::runtime_error("cannot read precision profile");
        RuntimeProfile p;
        p.sha = hash(text);
        p.json = flow::parse_json(text);
        const auto& j = p.json;
        if (j.at("schema").str() != "sprezzatura-precision-v1" || j.at("status").str() != "validated")
            throw std::runtime_error("expected a validated precision profile");
        p.side = j.at("side").size_value();
        if (p.side < 32 || p.side > 512) throw std::runtime_error("invalid profile side");
        p.accelerate = j.has("accelerate") && j.at("accelerate").boolean();
        p.adaptive = j.has("adaptive") && !j.at("adaptive").is_null();
        p.border = j.at("border").size_value();
        if (p.border >= p.side/2 || j.at("backend").str().empty())
            throw std::runtime_error("invalid precision profile geometry or backend");
        if (p.adaptive) {
            const auto& t = j.at("adaptive").at("threshold");
            p.threshold = t.is_null() ? 0.0 : t.number();
            if (!(p.threshold >= 0 && p.threshold <= 1.000001))
                throw std::runtime_error("invalid adaptive policy");
        }
        return p;
    }

    void check(const std::string& precision, const std::string& layout, const std::string& backend) const {
        if (precision != "bf16" || layout != "first" ||
            json.at("backend").str() != backend)
            throw std::runtime_error("precision profile requires matching channel-first BF16 backend");
    }

    // Same rounded uncertainty statistic as quant_geometry.risk(). A null
    // threshold is represented by zero, so every window takes the reference.
    bool fallback(const std::vector<float>& values, const std::vector<float>& phase = {}) const {
        const auto volume = side*side*side;
        const bool qual = phase.empty();
        if (values.size() != (qual ? 2 : 1)*volume || (!qual && phase.size() != volume))
            throw std::runtime_error("adaptive map size mismatch");
        for (float v : values) if (!std::isfinite(v)) return true;
        for (float v : phase) if (!std::isfinite(v)) return true;
        double sum = 0;
        std::size_t count = 0;
        for (auto z = border; z < side-border; ++z)
            for (auto y = border; y < side-border; ++y)
                for (auto x = border; x < side-border; ++x) {
                    const auto i = (z*side+y)*side+x;
                    if (qual) {
                        for (auto k : {i, volume+i}) {
                            const double p = values[k];
                            if (p < 0 || p > 1) return true;
                            sum += 4*p*(1-p);
                            ++count;
                        }
                    } else if (values[i] >= 0) {
                        const double p = phase[i];
                        sum += 2*std::abs(p-std::nearbyint(p));
                        ++count;
                    }
                }
        return (count ? std::nearbyint(sum/double(count)*1e6)/1e6 : 1.0) >= threshold;
    }
};
} // namespace wf::nn::quant
