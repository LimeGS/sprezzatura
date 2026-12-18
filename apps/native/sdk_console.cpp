#include "sdk_console.hpp"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <fcntl.h>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

namespace sdk {
namespace {
using wf::flow::parse_json;
using Error = std::runtime_error;
const Strings commands{"doctor", "migrate", "rollback", "archive", "inspect", "plan",
                       "solve", "resume", "resume-to", "verify", "snapshot"};
const Strings profiles{"solver", "prepared", "ct", "inference", "fibres", "geometry",
                       "visualization", "cuda", "studio", "all"};

bool contains(const Strings& values, const std::string& value) {
    return std::find(values.begin(), values.end(), value) != values.end();
}

std::string join(const Strings& values, std::string_view separator) {
    std::string result;
    for (const auto& value : values) {
        if (!result.empty()) result += separator;
        result += value;
    }
    return result;
}

Strings positional(const std::string& command) {
    if (command.empty() || command == "doctor") return {};
    if (command == "archive" || command == "rollback") return {"source", "destination"};
    if (command == "migrate") return {"recipe", "source", "destination"};
    if (command == "inspect" || command == "plan") return {"problem"};
    if (command == "verify" || command == "snapshot") return {"problem", "workspace"};
    return {"problem", "workspace", "iterations"};
}

Strings names(const std::string& command) {
    if (command.empty())
        return {"--help", "--executable", "--backend", "--block-size", "--workers",
                "--coarse-factor", "--spill-rows", "--amg"};
    if (command == "doctor") return {"--help", "--library", "--profile"};
    if (command == "migrate") return {"--help", "--target", "--checkpoint-sha256"};
    if (command == "archive") return {"--help", "--checkpoint-sha256", "--run-sha256", "--order"};
    if (command == "rollback")
        return {"--help", "--checkpoint-sha256", "--run-sha256", "--trust-legacy-report", "--order"};
    return {"--help"};
}

void usage(std::ostream& out, const std::string& command, bool help) {
    out << "usage: sprezzatura-sdk ";
    if (command.empty()) {
        out << "[-h] [--executable EXECUTABLE] [--backend {cpu}]\n"
               "                       [--block-size BLOCK_SIZE] [--workers WORKERS]\n"
               "                       [--coarse-factor COARSE_FACTOR] [--spill-rows] [--amg]\n"
               "                       {" << join(commands, ",") << "} ...\n";
        if (help)
            out << "\nSolve or verify a prepared WFROWS1 problem with the CPU pilot.\n\n"
                   "  doctor          solve and verify a two-node CPU fixture\n"
                   "  migrate         unsupported legacy warm start (refuses without writing)\n"
                   "  rollback        restore the original scientific generation into a fresh directory\n"
                   "  archive         preserve a stopped scientific generation\n\n"
                   "  --block-size    multiplicative Schwarz nodes per block (budget in sweeps)\n"
                   "  --workers       guarded Schwarz workers (1..32)\n"
                   "  --coarse-factor trilinear Schwarz coarse grid spacing (2..65536)\n"
                   "  --spill-rows    store sparse rows in an anonymous file\n"
                   "  --amg           resident algebraic multigrid PCG on supported anchored graphs\n";
    } else {
        out << command << " [-h] ";
        if (command == "doctor") {
            out << "[--library LIBRARY] [--profile {" << join(profiles, ",") << "}]\n";
            if (help)
                out << "  --library       also test the matching trusted libwf_solver shared object\n"
                       "  --profile       inspect local distribution metadata without loading runtimes\n"
                       "                  (repeatable, solver and prepared also run the CPU probe)\n";
        } else {
            if (command == "migrate")
                out << "[--target {blocks,prepared}] [--checkpoint-sha256 CHECKPOINT_SHA256] ";
            if (command == "archive" || command == "rollback") {
                out << "--checkpoint-sha256 CHECKPOINT_SHA256 ";
                out << (command == "archive" ? "--run-sha256 RUN_SHA256 "
                                             : "(--run-sha256 RUN_SHA256 | --trust-legacy-report) ");
                out << "[--order ORDER] ";
            }
            out << join(positional(command), " ") << '\n';
            if (help && command == "migrate") out << "  --checkpoint-sha256  pin the original CHECKPOINT.json\n";
            if (help && command == "rollback")
                out << "  --run-sha256           independent digest of RUN.json\n"
                       "  --trust-legacy-report  only for an independently authenticated old report\n";
            if (help && (command == "archive" || command == "rollback"))
                out << "  --order  original custom traversal NPY\n";
        }
    }
    if (help) out << "  -h, --help      show this help message and exit\n";
}

struct Syntax : Error { using Error::Error; };

long integer(const std::string& text, const std::string& name) {
    // Accept decimal separators and leading signs just as int(text) does.
    std::string digits;
    const auto first = text.find_first_not_of(" \t\r\n\f\v");
    if (first != std::string::npos) {
        const auto last = text.find_last_not_of(" \t\r\n\f\v");
        for (auto i = first; i <= last; ++i) {
            if (text[i] == '+' && i == first) continue;
            if (text[i] == '_' && i > first && i < last
                && text[i - 1] >= '0' && text[i - 1] <= '9'
                && text[i + 1] >= '0' && text[i + 1] <= '9') continue;
            digits += text[i];
        }
    }
    long value{};
    const auto end = digits.data() + digits.size();
    auto [ptr, ec] = std::from_chars(digits.data(), end, value);
    if (ptr != end || ec == std::errc::invalid_argument || text.starts_with("+-"))
        throw Syntax("argument " + name + ": invalid int value: '" + text + "'");
    // All supported domains are much smaller. Out-of-range integers are
    // well-formed arguments, so let the operation reject them with status 1.
    return ec == std::errc::result_out_of_range ? -1 : value;
}

void choice(const std::string& name, const std::string& value, const Strings& choices) {
    if (!contains(choices, value))
        throw Syntax("argument " + name + ": invalid choice: '" + value
                     + "' (choose from " + join(choices, ", ") + ")");
}

bool option(const std::string& text) {
    return text.size() > 1 && text[0] == '-' && text.find_first_not_of("0123456789", 1) != std::string::npos;
}

bool parse(Options& args, int argc, char** argv) {
    bool flags = true, repeated_factor = false, repeated_amg = false;
    auto& cmd = args.command;
    for (int i = 2; i < argc; ++i) {
        const std::string text = argv[i];
        if (flags && text == "--") {
            flags = false;
            continue;
        }
        if (!flags || !option(text)) {
            if (cmd.empty()) {
                choice("command", text, commands);
                cmd = text;
            } else args.paths.push_back(text);
            continue;
        }
        const auto eq = text.find('=');
        std::string key = text.substr(0, eq);
        if (key == "-h") key = "--help";
        Strings matches;
        for (const auto& flag : names(cmd))
            if (flag.starts_with(key)) matches.push_back(flag);
        if (matches.empty()) throw Syntax("unrecognized arguments: " + text);
        if (matches.size() > 1) throw Syntax("ambiguous option: " + key + " could match " + join(matches, ", "));
        key = matches.front();
        if (key == "--help" || key == "--spill-rows" || key == "--amg" || key == "--trust-legacy-report") {
            if (eq != std::string::npos)
                throw Syntax("argument " + key + ": ignored explicit argument '" + text.substr(eq + 1) + "'");
            if (key == "--help") {
                usage(std::cout, cmd, true);
                return false;
            }
            if (key == "--amg") {
                repeated_amg = args.amg;
                args.amg = true;
            } else if (key == "--spill-rows") args.spill = true;
            else {
                if (args.run) throw Syntax("argument --trust-legacy-report: not allowed with argument --run-sha256");
                args.trust = true;
            }
            continue;
        }
        if (eq == std::string::npos && (i + 1 == argc || option(argv[i + 1])))
            throw Syntax("argument " + key + ": expected one argument");
        const std::string value = eq == std::string::npos ? argv[++i] : text.substr(eq + 1);
        if (key == "--backend") choice(key, value, {"cpu"});
        else if (key == "--target") choice(key, value, {"blocks", "prepared"});
        else if (key == "--profile") {
            choice(key, value, profiles);
            args.profiles.push_back(value);
        } else if (key == "--executable") args.executable = value;
        else if (key == "--library") args.library = value;
        else if (key == "--block-size") args.width = integer(value, key);
        else if (key == "--workers") args.workers = integer(value, key);
        else if (key == "--coarse-factor") {
            repeated_factor = args.factor.has_value();
            args.factor = integer(value, key);
        } else if (key == "--order") args.order = value;
        else if (key == "--checkpoint-sha256") args.checkpoint = value;
        else if (key == "--run-sha256") {
            if (args.trust) throw Syntax("argument --run-sha256: not allowed with argument --trust-legacy-report");
            args.run = value;
        }
    }
    if (cmd.empty()) throw Syntax("the following arguments are required: command");
    const auto required = positional(cmd);
    Strings missing;
    for (auto i = args.paths.size(); i < required.size(); ++i) missing.push_back(required[i]);
    if ((cmd == "archive" || cmd == "rollback") && !args.checkpoint) missing.emplace_back("--checkpoint-sha256");
    if (cmd == "archive" && !args.run) missing.emplace_back("--run-sha256");
    if (!missing.empty()) throw Syntax("the following arguments are required: " + join(missing, ", "));
    if (cmd == "rollback" && !args.run && !args.trust)
        throw Syntax("one of the arguments --run-sha256 --trust-legacy-report is required");
    if (args.paths.size() > required.size())
        throw Syntax("unrecognized arguments: " + join(Strings(args.paths.begin() + static_cast<std::ptrdiff_t>(required.size()), args.paths.end()), " "));
    if (!required.empty() && required.back() == "iterations")
        args.iterations = integer(args.paths.back(), "iterations");
    if (cmd != "doctor") {
        if (repeated_amg || (args.amg && args.workers)) throw Syntax("specify --amg once, without --workers");
        if (repeated_factor) throw Syntax("duplicate --coarse-factor");
    }
    return true;
}

// Only the installed SDK can see its interpreter's distribution metadata
// and the scientific checkpoint adapter. Never load an interpreter here.
int descriptor() {
    const auto* value = std::getenv("SPREZZATURA_CONSOLE_FD");
    if (!value) return -1;
    int fd = -1;
    const std::string_view text(value);
    const auto end = text.data() + text.size();
    auto [ptr, ec] = std::from_chars(text.data(), end, fd);
    if (ec != std::errc{} || ptr != end || fd < 3) throw Error("invalid SDK descriptor");
    return fd;
}

Json binding(Json::Object request) {
    const auto fd = descriptor();
    if (fd < 0) throw Error("use sprezzatura-sdk for this SDK operation");
    const std::string line = Json(std::move(request)).dump() + '\n';
    std::string_view pending(line);
    while (!pending.empty()) {
        const auto n = write(fd, pending.data(), pending.size());
        if (n <= 0) throw Error("SDK request failed");
        pending.remove_prefix(static_cast<std::size_t>(n));
    }
    std::string response;
    while (!response.ends_with('\n')) {
        char block[4096];
        const auto n = read(fd, block, sizeof block);
        if (n <= 0 || response.size() > (16U << 20)) throw Error("invalid SDK response");
        response.append(block, static_cast<std::size_t>(n));
    }
    auto result = parse_json(response);
    if (result.has("error")) throw Error(result.at("error").str());
    return result;
}

Json migration(const Options& args) {
    if (args.amg) throw Error("checkpoint migration uses the recipe preconditioner");
    if (args.command == "migrate")
        throw Error("Unsupported winding-block-solve-v1 conversion: the source observation "
                    "operator and sweep residual cannot be independently reconstructed from "
                    "CHECKPOINT.json. Preserve the original run; no native session was created.");
    if (args.executable != "sprezzatura-native" || args.width || args.workers.value_or(1) != 1
        || args.factor || args.spill) throw Error(args.command + " takes no solver controls");
    Json::Object pins{{"checkpoint_sha256", Json(*args.checkpoint)}};
    if (args.run) pins["run_sha256"] = Json(*args.run);
    if (args.trust) pins["trust_legacy_report"] = Json(true);
    if (args.order) pins["order"] = Json(*args.order);
    return binding({{"method", Json(args.command)}, {"source", Json(args.paths[0])},
                    {"destination", Json(args.paths[1])}, {"pins", Json(std::move(pins))}});
}

int doctor(const Options& args, const std::string& program) {
    if (args.width || args.workers || args.factor || args.amg || args.spill)
        throw Error("doctor uses a fixed CPU probe without solver overrides");
    if (args.profiles.empty()) {
        std::cout << probe(args, program).dump() << '\n';
        return 0;
    }
    Json::Object results;
    Json::List requested;
    for (const auto& name : args.profiles)
        if (name != "solver") requested.emplace_back(name);
    if (!requested.empty())
        results = binding({{"method", Json(std::string("inventory"))}, {"profiles", Json(std::move(requested))}}).object();
    if (args.library || contains(args.profiles, "solver") || contains(args.profiles, "prepared")
        || contains(args.profiles, "all")) {
        Json::Object solver;
        try {
            solver = probe(args, program).object();
            solver["status"] = Json(std::string("PASS"));
        } catch (const std::exception& error) {
            solver["status"] = Json(std::string("FAIL"));
            solver["error"] = Json(std::string(error.what()));
        }
        results["solver"] = Json(std::move(solver));
    }
    bool failed = false;
    for (const auto& [name, row] : results) {
        const auto& status = row.at("status").str();
        failed |= status != "DETECTED" && status != "PASS";
    }
    std::cout << "{\"profiles\":" << Json(std::move(results)).dump() << "}\n";
    return failed ? 1 : 0;
}
} // namespace
} // namespace sdk

int sdk_console(int argc, char** argv) {
    sdk::Options args;
    try {
        if (const auto fd = sdk::descriptor(); fd >= 0 && fcntl(fd, F_SETFD, FD_CLOEXEC) == -1)
            throw std::runtime_error("cannot isolate SDK descriptor");
        if (!sdk::parse(args, argc, argv)) return 0;
        if (args.command == "doctor") return sdk::doctor(args, argv[0]);
        if (args.command == "migrate" || args.command == "archive" || args.command == "rollback") {
            std::cout << sdk::migration(args).dump() << '\n';
            return 0;
        }
        return sdk::session(args, argv[0]);
    } catch (const sdk::Syntax& error) {
        sdk::usage(std::cerr, args.command, false);
        std::cerr << "sprezzatura-sdk: error: " << error.what() << '\n';
        return 2;
    } catch (const std::exception& error) {
        if (args.command == "doctor")
            std::cout << "{\"error\":" << wf::flow::quote_json(error.what()) << "}\n";
        else std::cerr << error.what() << '\n';
        return 1;
    }
}
