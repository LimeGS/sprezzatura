#pragma once

#include <array>
#include <cstdint>
#include <string_view>
#include <vector>

namespace sdk {
using Shape = std::array<std::int64_t, 3>;
std::vector<std::int64_t> decode_order(std::string_view raw, std::size_t total);
void validate_chunk(std::string_view raw, const Shape& dims);
} // namespace sdk
