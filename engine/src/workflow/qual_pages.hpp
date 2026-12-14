// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "wf/qual.hpp"
#include <functional>

namespace wf::flow::disk {
// Global pooled coordinates stay in the original tracer's signed int range.
// Full-resolution channels use 64-bit offsets, never a dense int index.
bool qual_supported(Shape shape, int factor) noexcept;
using QualSink = std::function<void(QualResult&&)>;
void trace_qual(const Path& channels, bool last, const Path& observed,
                const Path& support, Shape shape, const Geometry& geometry,
                double weight, int factor, const QualSink& emit,
                const Path& dir=std::filesystem::temp_directory_path());
} // namespace wf::flow::disk
