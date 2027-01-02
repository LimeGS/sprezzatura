#pragma once

#include <cstdlib>
#include <string>
#include <string_view>

namespace wf::flow {

inline constexpr const char* kFibreV2Pin =
    "b8519a4ce4044c93ed98af0c278628fdcdfdd8808275b3c8becd7211f38b7967";
inline constexpr const char* kWsmV3Pin =
    "f4a8747c12cf499ead3cb25ece58ee812b20f88eb102768046b8b601c720e0d9";
inline constexpr const char* kCheckpointSha256Env = "SPREZZATURA_NN_CHECKPOINT_SHA256";

inline bool valid_sha256(std::string_view text) {
    return text.size() == 64 &&
           text.find_first_not_of("0123456789abcdef") == std::string_view::npos;
}

template <typename RequireFn>
inline std::string resolve_pin(std::string_view explicit_pin, std::string_view alias_name,
                               std::string_view alias_sha, bool allow_env, RequireFn&& require) {
    if (explicit_pin == alias_name) return std::string(alias_sha);
    if (!explicit_pin.empty()) {
        require(valid_sha256(explicit_pin),
                "invalid 64-hex checkpoint digest: " + std::string(explicit_pin));
        return std::string(explicit_pin);
    }
    if (allow_env) {
        if (const char* env = std::getenv(kCheckpointSha256Env); env && *env) {
            const std::string text(env);
            require(valid_sha256(text), std::string("invalid ") + kCheckpointSha256Env);
            return text;
        }
    }
    return std::string(alias_sha);
}

}  // namespace wf::flow
