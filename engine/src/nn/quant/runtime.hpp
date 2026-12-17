#pragma once

#include "surface_input.hpp"

#include <algorithm>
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
    bool winding_margin = false, protect_phase = false;
    std::size_t reference_border = 0, overlap_power = 1;

    bool dual_pass() const { return reference_border || protect_phase; }

    // Blend only after both networks have finished, before computing gradients.
    // The protected phase covers the whole volume, including its boundaries.
    void restore(std::vector<float>& dst, const std::vector<float>& ref, bool phase) const {
        const auto volume = side*side*side;
        if (!volume || dst.size() != ref.size() || dst.size()%volume)
            throw std::runtime_error("inconsistent reference maps");
        if (phase && protect_phase) { dst = ref; return; }
        const auto inside = [&](std::size_t i) { return i >= reference_border && i < side-reference_border; };
        for (std::size_t i = 0; i < dst.size(); ++i)
            if (!inside(i%side) || !inside(i/side%side) || !inside(i/side/side%side)) dst[i] = ref[i];
    }

    void taper(std::vector<float>& weights) const {
        if (overlap_power == 2)
            for (auto& w : weights) w *= w;
    }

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
        // Legacy workers reject v2 instead of using raw calibration on scaled CT.
        const bool raw = profile_input(j) == SurfaceInput::raw;
        const auto schema = raw ? "sprezzatura-precision-v2" : "sprezzatura-precision-v1";
        if (j.at("schema").str() != schema || (raw && j.at("model").str() != "winding") ||
            j.at("status").str() != "validated")
            throw std::runtime_error("expected a validated precision profile");
        p.side = j.at("side").size_value();
        if (p.side < 32 || p.side > 512) throw std::runtime_error("invalid profile side");
        p.accelerate = j.has("accelerate") && j.at("accelerate").boolean();
        p.adaptive = j.has("adaptive") && !j.at("adaptive").is_null();
        p.border = j.at("border").size_value();
        if (p.border >= p.side/2 || j.at("backend").str().empty())
            throw std::runtime_error("invalid precision profile geometry or backend");
        if (j.has("reference_border")) p.reference_border = j.at("reference_border").size_value();
        if (j.has("protect_phase")) p.protect_phase = j.at("protect_phase").boolean();
        if (j.has("overlap_power")) p.overlap_power = j.at("overlap_power").size_value();
        if ((p.adaptive && p.overlap_power != 1) || p.reference_border >= p.side/2 || p.overlap_power < 1 || p.overlap_power > 2 ||
            ((p.dual_pass() || p.overlap_power != 1) && j.at("model").str() != "winding"))
            throw std::runtime_error("invalid Winding protection");
        if (p.adaptive) {
            if (j.at("adaptive").has("metric")) {
                p.winding_margin = j.at("adaptive").at("metric").str() == "winding-margin-v1";
                if (!(p.winding_margin ? j.at("model").str() == "winding" :
                      j.at("model").str() == "qual" && j.at("adaptive").at("metric").str() == "ridge-margin-v1"))
                    throw std::runtime_error("incompatible precision risk metric");
            }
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
        if (winding_margin) {
            if (qual) throw std::runtime_error("missing Winding phase");
            constexpr float cutoff = -1.38629436f;
            std::size_t near = 0, observed = 0;
            for (std::size_t i = 0; i < volume; ++i) {
                if (std::abs(values[i]-cutoff) <= .0625f) ++near;
                if (values[i] < cutoff) continue;
                ++observed;
                const double v = phase[i];
                if (std::abs(v-std::nearbyint(v)) >= .48) ++near;
            }
            const auto risk = observed ? std::min(1., double(near)/double(observed)) : 1.;
            return std::nearbyint(risk*1e6)/1e6 >= threshold;
        }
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
