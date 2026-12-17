#pragma once
#include "pth.hpp"
#include <string>
#include <vector>

namespace wf::nn {

/// Runs one worker command. Returns the exit status.
///   fibre-unet DEVICE CHECKPOINT STAGE --stream WINDOW BORDER BATCH PRECISION ENGINE OUTPUT
///   --winding-identity ENGINE DEVICE...
///   winding-surface DEVICE CHECKPOINT STAGE --stream RATIO SPACING_UM INVALID BATCH ENGINE [PROFILE_SHA256]
///   inspect CHECKPOINT
///   surface-maps DEVICE CHECKPOINT SIDE
///   selftest DEVICE
int command(const std::vector<std::string>& args);

/// Retired checkpoints. Refuse them even with an operator digest override.
inline constexpr const char* RETIRED_FIBRE = "b8519a4ce4044c93ed98af0c278628fdcdfdd8808275b3c8becd7211f38b7967";
inline constexpr const char* RETIRED_WINDING = "812916b7b79d3755b71c7185bc6e80f5b454dcc01baed17cad4da55a0db8afb9";
/// winding_surface_model_v2, wsm_v2_ckpt_025000.pt.
inline constexpr const char* RETIRED_SURFACE = "c10f3599a2602764fd7ac61dd05076caa25ef7d4b5e4e6987d2603e524e3e83e";

void authenticate_checkpoint(const std::string& sha256);

struct SurfaceCheckpoint {
    Checkpoint checkpoint;
    bool averaged;
    std::size_t grid;
    float turns;
};

SurfaceCheckpoint read_surface_checkpoint(const std::string& path);

/// Compares each operation of a backend with the CPU float32 reference. Returns 0 if all agree.
int selftest(const std::string& device, const std::string& precision, const std::string& layout);

} // namespace wf::nn
