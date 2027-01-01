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
/// Both overloads throw Error(SZ_INVALID) before dispatch for an embedded NUL.
[[nodiscard]] inline Result run(const std::vector<std::string>& words) {
    std::vector<const char*> args;
    args.reserve(words.size());
    for (const auto& w : words) {
        if (w.find('\0') != std::string::npos) throw Error(SZ_INVALID, "command words cannot contain NUL");
        args.push_back(w.c_str());
    }
    char* out = nullptr;
    char* err = nullptr;
    const int code = sz_run_v1(args.data(), args.size(), &out, &err);
    std::unique_ptr<char, void (*)(char*)> hold_out(out, sz_free_v1), hold_err(err, sz_free_v1);
    if (code == SZ_INVALID || code == SZ_BUSY || code == SZ_NO_MEMORY)
        throw Error(code, err ? err : "sprezzatura SDK call failed");
    return Result{code, out ? out : "", err ? err : ""};
}

/// True when an option name is a valueless CLI flag in `sprezzatura`.
[[nodiscard]] inline bool is_flag_option(const std::string& key) {
    return key == "online" || key == "once" || key == "spiral" || key == "stitch" ||
           key == "spill-rows" || key == "audit" || key == "sheet-lock" || key == "keep" ||
           key == "json" || key == "heartbeats" || key == "no-write-npy" ||
           key == "pixel-lock" || key == "turn-metric-strict";
}

/// Run a command given as its words and a map of options. Each key is an option
/// name without the leading dashes. These 13 flags accept `"true"`: `online`,
/// `once`, `spiral`, `stitch`, `spill-rows`, `audit`, `sheet-lock`, `keep`,
/// `json`, `heartbeats`, `no-write-npy`, `pixel-lock` and `turn-metric-strict`.
/// Use the command-word overload for all other valueless flags.
[[nodiscard]] inline Result run(const std::vector<std::string>& command,
                                const std::map<std::string, std::string>& options) {
    auto words = command;
    for (const auto& [key, value] : options) {
        words.push_back("--" + key);
        if (!is_flag_option(key)) words.push_back(value);
        else if (value != "true") throw Error(SZ_INVALID, "--" + key + " takes no value");
    }
    return run(words);
}

/// Discover the configured Studio server's authenticated tools and schemas.
[[nodiscard]] inline Result remote_list(const std::string& correlation = {}) {
    std::vector<std::string> words{"remote", "list"};
    if (!correlation.empty()) words.insert(words.end(), {"--correlation", correlation});
    return run(words);
}

/// Call one Studio tool with a JSON argument object. Inspect json even on failure.
[[nodiscard]] inline Result remote_call(const std::string& tool, const std::string& arguments = "{}",
                                        const std::string& correlation = {}) {
    std::vector<std::string> words{"remote", "call", "--tool", tool, "--arguments", arguments};
    if (!correlation.empty()) words.insert(words.end(), {"--correlation", correlation});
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
