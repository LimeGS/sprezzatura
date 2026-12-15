#pragma once
/// @file
/// @brief Filter bounded geometry batches on the CPU.
///
/// Guide: docs/ref/native-predicates.md

#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

/// The source package builds the pinned native CPU kernel into wf_workflow.
extern "C" int wf_cpu_filter(int mode, int n, const double* rows, std::int8_t* output);

namespace wf::flow {
/// Geometry test of classify_predicates.
enum class Predicate {
    coverage=0,     ///< Point coverage by a triangle.
    orientation=1,  ///< Triangle orientation.
    contact=2       ///< Contact between triangles.
};

/// A flat FP64 buffer of 1..65536 rows, 24 columns per row. See
/// docs/ref/native-predicates.md for the fields of each mode. Preserve -1 for
/// unresolved rows. A downstream caller needs an exact test for these rows.
inline std::vector<std::int8_t> classify_predicates(Predicate mode, std::span<const double> rows) {
    constexpr std::size_t columns=24;
    if (rows.empty() || rows.size()%columns || rows.size()>65536*columns)
        throw std::invalid_argument("expected 1..65536 predicate rows of 24 doubles");
    std::vector<std::int8_t> result(rows.size()/columns);
    const int status=wf_cpu_filter(static_cast<int>(mode),static_cast<int>(result.size()),
                                   rows.data(),result.data());
    if (status==-3) throw std::runtime_error("unsupported floating point environment");
    if (status) throw std::invalid_argument("invalid predicate mode or batch");
    for (auto code:result)
        if (code < -1 || code > 1) throw std::runtime_error("invalid predicate classification");
    return result;
}
} // namespace wf::flow
