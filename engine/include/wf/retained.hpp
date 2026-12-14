#pragma once
#include "wf/json.hpp"

#include <cstdint>

namespace wf::flow {
enum class RetainedStatus { absent, importing, complete };
// Verify a stopped historical AFV import. The source file and optional
// geometry descriptor must be local. Relative source paths start at base.
RetainedStatus validate_retained(const Path& run,const Json& config,const Path& base={});

struct RawCurve {
    std::int64_t id,seed;
    std::vector<Vec> points_xyz,tangents_xyz;
};
struct CurveSelection {
    std::size_t next_seed=0;
    std::vector<RawCurve> curves;
};
// Bounds use ZYX coordinates. Results include whole candidate curves,
// ordered by journal ID. The complete seed ledger is checked on every read.
CurveSelection journal_curves(const Path& database,const Json& identity,int family,
                              Vec lo_zyx,Vec hi_zyx,std::size_t max_points=1U<<22);
} // namespace wf::flow
