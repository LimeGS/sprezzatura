#pragma once
/// @file
/// @brief C++ interface of libsprezzatura: every workflow command in process.
///
/// Header-only layer over sprezzatura.h. Link libsprezzatura, for example
/// with `find_package(Sprezzatura)` and `Sprezzatura::sdk`. For the numerical
/// building blocks link `Sprezzatura::workflow` and include the wf/ headers.

#include "sprezzatura/sprezzatura.h"

#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

/// C++ interface of the Sprezzatura workflow SDK.
namespace sprezzatura {

/// Outcome of one command.
struct Result {
    int code = 0;        ///< Exit code of the command, as for the executable.
    std::string json;    ///< Text the command printed, usually one JSON object.
    std::string error;   ///< "<class> error: <text>" after a failure, else empty.
    /// True when the command finished with exit code 0.
    [[nodiscard]] bool ok() const { return code == 0; }
};

/// A failure of the call itself: invalid arguments, a busy SDK or no memory.
class Error : public std::runtime_error {
public:
    /// Store the SDK status and its message.
    Error(int status, const std::string& message) : std::runtime_error(message), status_(status) {}
    /// SZ_INVALID, SZ_BUSY or SZ_NO_MEMORY.
    [[nodiscard]] int status() const { return status_; }

private:
    int status_;
};

/// Run the command words exactly as on the command line, without the program name.
[[nodiscard]] inline Result run(const std::vector<std::string>& words) {
    std::vector<const char*> args;
    args.reserve(words.size());
    for (const auto& w : words) args.push_back(w.c_str());
    char* out = nullptr;
    char* err = nullptr;
    const int code = sz_run_v1(args.data(), args.size(), &out, &err);
    std::unique_ptr<char, void (*)(char*)> hold_out(out, sz_free_v1), hold_err(err, sz_free_v1);
    if (code == SZ_INVALID || code == SZ_BUSY || code == SZ_NO_MEMORY)
        throw Error(code, err ? err : "sprezzatura SDK call failed");
    return Result{code, out ? out : "", err ? err : ""};
}

/// Run a command given as its words and a map of options. Each key is an option
/// name without the leading dashes. Flag options take the value "true".
[[nodiscard]] inline Result run(const std::vector<std::string>& command,
                                const std::map<std::string, std::string>& options) {
    auto words = command;
    for (const auto& [key, value] : options) {
        words.push_back("--" + key);
        if (key != "online" && key != "once") words.push_back(value);
        else if (value != "true") throw Error(SZ_INVALID, "--" + key + " takes no value");
    }
    return run(words);
}

/// Ask the active command to stop at its next checkpoint.
inline void cancel() { sz_cancel_v1(); }

/// JSON catalogue of commands, options and configuration schemas.
[[nodiscard]] inline std::string catalogue() { return sz_catalogue_v1(); }

/// SHA-256 of the loaded library, which receipts record.
[[nodiscard]] inline std::string identity() {
    char digest[65] = {};
    if (sz_identity_v1(digest) != 0) throw Error(SZ_INVALID, "cannot hash the SDK library");
    return digest;
}

}  // namespace sprezzatura
