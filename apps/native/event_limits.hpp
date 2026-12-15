#pragma once

#include "wf/events.hpp"

namespace wf::flow {
// Only the executable owns process signal handlers. This applies to both
// direct commands and jobs opened by the worker or its queue.
inline events::Limits workflow_event_limits() {
    auto limits=events::limits_from_environment();
#ifdef SPREZZATURA_SDK
    limits.install_crash_handler=false;
#endif
    return limits;
}
} // namespace wf::flow
