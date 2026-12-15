#pragma once
#include <string>
#include <vector>

namespace wf::nn {

/// Runs one worker command. Returns the exit status.
///   qual-v2 DEVICE CHECKPOINT STAGE --stream WINDOW BORDER BATCH PRECISION ENGINE OUTPUT
///   winding-surface DEVICE CHECKPOINT STAGE --stream RATIO SPACING_UM INVALID BATCH ENGINE
///   inspect CHECKPOINT
///   selftest DEVICE
int command(const std::vector<std::string>& args);

/// SHA-256 of the published checkpoints.
inline constexpr const char* QUAL_SHA256 = "b8519a4ce4044c93ed98af0c278628fdcdfdd8808275b3c8becd7211f38b7967";
inline constexpr const char* WINDING_SHA256 = "812916b7b79d3755b71c7185bc6e80f5b454dcc01baed17cad4da55a0db8afb9";

/// Compares each operation of a backend with the CPU float32 reference. Returns 0 if all agree.
int selftest(const std::string& device, const std::string& precision, const std::string& layout);

} // namespace wf::nn
