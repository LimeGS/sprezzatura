#pragma once

#include "wf/ridge.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace f9trace {

/// Resident, batch-one presence network and the common native ridge detector.
/// For fiber9q, path and digest refer to the export manifest. For qual, they
/// refer to the published checkpoint. checkpoint_pin always pins the source.
class Predictor {
public:
    Predictor(std::string device, std::string kind, std::string path, std::string digest,
              std::string checkpoint_pin, int side);
    ~Predictor();
    std::string describe() const;

    /// CT is contiguous uint8 ZYX. Returned families correspond to classes
    /// 1 and 2. Coordinates are XYZ in the full input tile, including halo.
    std::array<std::vector<wf::flow::RidgeNode>, 2> predict(std::span<const std::uint8_t> ct, int border);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace f9trace
