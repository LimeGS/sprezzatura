#pragma once

#include "wf/ridge.hpp"
#include "trace_aux.hpp"
#include "trace_temperature.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace f9trace {

/// Shared inference at native resolution followed by one ridge pass per temperature.
struct SweepTile {
    std::vector<float> presence;
    double network_s = 0;
    std::array<double,temperatures_milli.size()> ridge_s{};
    std::array<std::array<std::vector<wf::flow::RidgeNode>,2>,temperatures_milli.size()> nodes;
};

/// Reuse full-precision, untrimmed tiles for consecutive trials. The file
/// must remain immutable throughout a replay worker's lifetime.
class Replay {
public:
    Replay(const std::string& device, int side);
    ~Replay();
    std::size_t pool_peak_bytes() const;
    std::array<std::vector<wf::flow::RidgeNode>, 2> predict(
        const std::string& path, std::size_t windows, std::size_t index,
        int border, int milli, float min_strength, double& ridge_s);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Resident, batch-one presence network and the common native ridge detector.
/// For fiber9q, path and digest refer to the export manifest. For qual, they
/// refer to the published checkpoint. checkpoint_pin always pins the source.
class Predictor {
public:
    Predictor(std::string device, std::string kind, std::string path, std::string digest,
              std::string checkpoint_pin, int side);
    ~Predictor();
    std::string describe() const;
    /// Lifetime high-water mark for this predictor's CUDA allocation pool.
    /// Zero when running the CPU reference.
    std::size_t pool_peak_bytes() const;

    /// Native softmax maps before tracing or trimming, float32 [V,H] × Z × Y × X.
    std::vector<float> probabilities(std::span<const std::uint8_t> ct);

    /// Keep full halos during each transformation and ridge measurement.
    SweepTile sweep(std::span<const std::uint8_t> ct, int border);

    /// CT is contiguous uint8 ZYX. Returned families correspond to classes
    /// 1 and 2. Coordinates are XYZ in the full input tile, including halo.
    /// If supplied, accumulate synchronized seconds through softmax and
    /// any view transforms. TTA uses four rotations of V2 presence only.
    std::array<std::vector<wf::flow::RidgeNode>, 2> predict(std::span<const std::uint8_t> ct, int border,
                                                            double* network_s = nullptr,
                                                            float min_strength = .25f, AuxRows* aux = nullptr,
                                                            bool tta = false);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace f9trace
