#pragma once
/// @file
/// @brief Verify retained AFV imports and read raw Qual curves.
///
/// Guide: docs/guides/field/native-retained.md
#include "wf/json.hpp"

#include <cstdint>

namespace wf::flow {
/// State of a stopped historical AFV import.
enum class RetainedStatus {
    absent,     ///< The run has no fibres/IMPORT.json.
    importing,  ///< The binding agrees with the run. No final receipt exists.
    complete    ///< The final receipt matches the binding and the SQLite digest.
};
/// Verify a stopped historical AFV import. The source file and optional
/// geometry descriptor must be local. Relative source paths start at base.
RetainedStatus validate_retained(const Path& run,const Json& config,const Path& base={});

/// One raw Qual curve from the journal.
struct RawCurve {
    std::int64_t id;                  ///< Journal ID.
    std::int64_t seed;                ///< Seed that produced the curve.
    std::vector<Vec> points_xyz;      ///< Points, XYZ.
    std::vector<Vec> tangents_xyz;    ///< Unit tangents, XYZ.
};
/// Result of journal_curves.
struct CurveSelection {
    std::size_t next_seed=0;          ///< Next seed of the journal.
    std::vector<RawCurve> curves;     ///< Whole candidate curves in journal ID order.
};
/// Bounds use ZYX coordinates. Results include whole candidate curves,
/// ordered by journal ID. The complete seed ledger is checked on every read.
CurveSelection journal_curves(const Path& database,const Json& identity,int family,
                              Vec lo_zyx,Vec hi_zyx,std::size_t max_points=1U<<22);
} // namespace wf::flow
