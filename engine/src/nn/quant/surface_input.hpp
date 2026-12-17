#pragma once

#include "wf/json.hpp"

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace wf::nn::quant {

// The worker always receives uint8 CT. Scaling by 1/255 before a unit
// deviation floor is equivalent to a floor of 255 on the original samples.
enum class SurfaceInput { scaled, raw };

inline SurfaceInput surface_input(const std::string& value) {
    if (value == "raw") return SurfaceInput::raw;
    if (value == "scaled") return SurfaceInput::scaled;
    throw std::runtime_error("SPREZZATURA_NN_SURFACE_INPUT is scaled or raw");
}

inline SurfaceInput configured_surface_input() {
    const char* value = std::getenv("SPREZZATURA_NN_SURFACE_INPUT");
    return value && *value ? surface_input(value) : SurfaceInput::scaled;
}

inline std::string input_name(SurfaceInput input) {
    return input == SurfaceInput::raw ? "raw" : "scaled";
}

inline float input_floor(SurfaceInput input) {
    return input == SurfaceInput::raw ? 1.f : 255.f;
}

// Older profiles and adapters were generated exclusively with scaled CT.
inline SurfaceInput profile_input(const flow::Json& profile) {
    // Legacy settings recorded the process environment, but the benchmark
    // ignored it and always used the 255 floor.
    if (!profile.has("surface_input")) return SurfaceInput::scaled;
    const auto input = surface_input(profile.at("surface_input").str());
    const auto key = "SPREZZATURA_NN_SURFACE_INPUT";
    if (profile.has("settings") && profile.at("settings").has(key) &&
        surface_input(profile.at("settings").at(key).str()) != input)
        throw std::runtime_error("inconsistent Winding surface input settings");
    return input;
}

inline void check_surface_input(const flow::Json& profile, SurfaceInput input) {
    if (profile_input(profile) != input)
        throw std::runtime_error("Winding profile surface input mismatch");
    if (profile.has("output_adapter") && profile_input(profile.at("output_adapter")) != input)
        throw std::runtime_error("Winding adapter surface input mismatch");
}

} // namespace wf::nn::quant
