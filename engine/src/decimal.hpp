#pragma once

#include <charconv>
#include <cmath>
#include <string_view>

#ifdef __APPLE__
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <locale.h>
#include <xlocale.h>
#endif

namespace wf {
// Parse the same bounded decimal grammar in WFROWS1 and saved generations.
inline bool parse_decimal(std::string_view word, double& value) {
#ifdef __APPLE__
    // Xcode 16 libc++ has only the integer overloads of from_chars. Use a
    // private locale, never the process locale, even during parallel replay.
    if (word.empty() || word.size() > 128 || word.front() == '+' ||
        word.find_first_not_of("0123456789.eE+-") != std::string_view::npos) return false;
    static const locale_t numeric = newlocale(LC_NUMERIC_MASK, "C", nullptr);
    if (!numeric) return false;
    char buffer[129];
    std::memcpy(buffer, word.data(), word.size());
    buffer[word.size()] = '\0';
    char* end = nullptr;
    errno = 0;
    value = strtod_l(buffer, &end, numeric);
    // Leave representable subnormals to the solver's explicit arithmetic guard.
    return end == buffer + word.size() && std::isfinite(value) &&
           !(errno == ERANGE && value == 0);
#else
    const auto end = word.data() + word.size();
    const auto [ptr, ec] = std::from_chars(word.data(), end, value);
    return ec == std::errc{} && ptr == end && std::isfinite(value);
#endif
}
}  // namespace wf
