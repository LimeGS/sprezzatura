#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <utility>

namespace wf::flow {
class Json;
const Json& project_files();
std::string project_operation(const std::string& operation,const Json& request,
                              const std::filesystem::path& config,const std::filesystem::path& output,
                              const std::string& binary);
Json expand_inline(const Json& request,const std::filesystem::path& base);
bool geometry_operation(const std::string& operation);
std::string queue_cuda_probe(const std::filesystem::path& root);
std::string queue_surface_cuda_probe(const std::filesystem::path& root);
Json queue_policy(const std::filesystem::path& root);
std::string engine_identity(const std::string& binary);
std::string project_rows(const Json& request,const std::filesystem::path& base,
                         const std::filesystem::path& output,const std::function<bool()>& stop);
std::string evaluate_geometry(const std::string& operation,const Json& recipe,
                              const std::filesystem::path& base,const std::filesystem::path& output,
                              bool project=false);
std::string inspect_source(const std::string& operation,const std::filesystem::path& path);
// Execute one trusted assignment in the caller's private root.
// Return the JSON completion and its exit code. The CLI handles signals
// separately. An exception can follow a durable workspace change.
std::pair<std::string,int> workflow_worker(const std::filesystem::path& root,
                                         const std::filesystem::path& assignment,
                                         const std::string& binary_sha256,
                                         const std::function<bool()>& stop,
                                         const Json* policy=nullptr);
} // namespace wf::flow
