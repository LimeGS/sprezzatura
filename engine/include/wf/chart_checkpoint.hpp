#pragma once
#include "wf/json.hpp"

namespace wf::flow {
struct ChartCheckpoint {
    Mesh mesh;
    Json record;
};
ChartCheckpoint load_checkpoint(const Path& source,const Path& original,
                                const std::string& identity_hash,const std::string& latest_hash);
std::string continue_export(const Path& config,const Path& output);
std::string import_checkpoint(const Path& config,const Path& output);
}
