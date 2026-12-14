#pragma once
#include <cerrno>
#include <filesystem>
#include <string>
#include <system_error>

namespace wf::sys {
// Report a failed system call with errno and, when known, the path, so a
// full disk, a permission error and a device error read differently.
// Evaluate the call in the condition so errno still belongs to it.
inline void require_io(bool valid, const std::string& what, const std::filesystem::path& path = {}) {
    if (valid) return;
    const int code = errno;
    std::string text = what;
    if (!path.empty()) text += ": " + path.string();
    throw std::system_error(code ? code : EIO, std::generic_category(), text);
}
}  // namespace wf::sys
