#include "sdk_console.hpp"
#include "wf/prepared.hpp"
#include "wf/solver.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <openssl/evp.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <system_error>

extern char** environ;

namespace sdk {
namespace {
namespace fs = std::filesystem;
using Error = std::runtime_error;
using wf::flow::parse_json;

fs::path resolve(const std::string& name) {
    auto usable = [](const fs::path& path) {
        return access(path.c_str(), X_OK) == 0 && !fs::is_directory(path);
    };
    if (name.find('/') != std::string::npos) {
        if (usable(name)) return fs::canonical(name);
    } else {
        const char* env = std::getenv("PATH");
        std::istringstream path(env ? env : "/bin:/usr/bin");
        for (std::string dir; std::getline(path, dir, ':');) {
            auto candidate = fs::path(dir) / name;
            if (usable(candidate)) return fs::canonical(candidate);
        }
    }
    throw Error("install sprezzatura-native or provide its path: " + name);
}

std::string digest(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!stream || !ctx || !EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr))
        throw Error("cannot hash " + path.string());
    char buffer[65536];
    while (stream.read(buffer, sizeof buffer) || stream.gcount())
        if (!EVP_DigestUpdate(ctx.get(), buffer, static_cast<std::size_t>(stream.gcount())))
            throw Error("cannot hash " + path.string());
    unsigned char bytes[32];
    if (!stream.eof() || !EVP_DigestFinal_ex(ctx.get(), bytes, nullptr))
        throw Error("cannot hash " + path.string());
    constexpr char hex[] = "0123456789abcdef";
    std::string result;
    for (auto byte : bytes) {
        result += hex[byte >> 4];
        result += hex[byte & 15];
    }
    return result;
}

struct Reservation {
    int fd = -1;
    Reservation() = default;
    Reservation(const Reservation&) = delete;
    Reservation& operator=(const Reservation&) = delete;
    ~Reservation() { if (fd >= 0) close(fd); }
    void acquire(const fs::path& workspace) {
        const auto parent = workspace.parent_path();
        if (!fs::exists(workspace)) {
            // Keep the namespace reservation in the child if the caller dies.
            fd = open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
            if (fd < 0) throw std::system_error(errno, std::generic_category(), parent.string());
            if (fd < 3) {
                const int copy = fcntl(fd, F_DUPFD, 3);
                if (copy < 0) throw std::system_error(errno, std::generic_category(), "reserve workspace");
                close(fd);
                fd = copy;
            }
            if (flock(fd, LOCK_SH | LOCK_NB)) throw Error("another sweep consumer or writer is active");
        }
        const auto journal = parent / ("." + workspace.filename().string() + ".sweeps");
        if (fs::exists(journal / "managed") || fs::exists(journal / "history.sqlite"))
            throw Error("managed session requires run_policy");
    }
};

struct Capture {
    std::unique_ptr<FILE, int(*)(FILE*)> file{std::tmpfile(), std::fclose};
    int fd() const {
        if (!file) throw std::system_error(errno, std::generic_category(), "capture solver output");
        return fileno(file.get());
    }
    std::string read() const {
        if (std::fseek(file.get(), 0, SEEK_SET)) throw Error("cannot seek solver output");
        std::string text;
        char block[65536];
        while (auto size = std::fread(block, 1, sizeof block, file.get())) text.append(block, size);
        if (std::ferror(file.get())) throw Error("cannot read solver output");
        const auto end = text.find_last_not_of(" \t\r\n");
        text.erase(end == std::string::npos ? 0 : end + 1);
        return text;
    }
};

struct Actions {
    posix_spawn_file_actions_t value;
    static void check(int rc) {
        if (rc) throw std::system_error(rc, std::generic_category(), "launch solver");
    }
    Actions() { check(posix_spawn_file_actions_init(&value)); }
    Actions(const Actions&) = delete;
    Actions& operator=(const Actions&) = delete;
    ~Actions() { posix_spawn_file_actions_destroy(&value); }
};

std::string invoke(Strings args, const std::string& action, int& status) {
    Capture out, err;
    Actions actions;
    Actions::check(posix_spawn_file_actions_adddup2(&actions.value, out.fd(), STDOUT_FILENO));
    Actions::check(posix_spawn_file_actions_adddup2(&actions.value, err.fd(), STDERR_FILENO));
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    pid_t pid{};
    Actions::check(posix_spawn(&pid, argv.front(), &actions.value, nullptr, argv.data(), environ));
    int code{};
    while (waitpid(pid, &code, 0) < 0)
        if (errno != EINTR) throw std::system_error(errno, std::generic_category(), "wait for solver");
    status = WIFEXITED(code) ? WEXITSTATUS(code) : -WTERMSIG(code);
    if (status && !(action == "verify" && status == 2)) {
        auto message = err.read();
        throw Error(message.empty() ? action + " exited " + std::to_string(status) : message);
    }
    return out.read();
}

bool sha(const std::string& value) {
    return value.size() == 64 && value.find_first_not_of("0123456789abcdef") == std::string::npos;
}

void check_plan(const Json& plan, const Options& args) {
    const auto nodes = plan.at("nodes").size_value(), rows = plan.at("rows").size_value();
    const auto& method = plan.at("method").str();
    const auto bad = [] { throw Error("incompatible engine or problem"); };
    if (plan.at("backend").str() != "cpu" || plan.at("precision").str() != "float64"
        || !sha(plan.at("problem_sha256").str()) || plan.at("rtol").number() != wf::tolerance
        || !nodes || nodes > (args.spill ? wf::spill_nodes : 65536)
        || rows > (args.spill ? wf::spill_rows : 131072)) bad();
    if (args.width) {
        auto width = static_cast<std::size_t>(*args.width);
        if (method != "multiplicative-schwarz" || width > nodes || plan.at("block_size").size_value() != width
            || plan.at("blocks").size_value() != (nodes - 1) / width + 1
            || (args.factor && plan.at("coarse_factor").integer() != *args.factor)
            || plan.object().size() != (args.factor ? 10U : 9U)) bad();
    } else if (args.amg) {
        auto levels = plan.at("amg_levels").size_value();
        if (method != "amg-pcg" || plan.object().size() != 8 || !levels || levels > 12
            || nodes > 8192 || rows > 32768) bad();
        auto remaining = std::min(nodes, rows);
        while (--levels) {
            if (remaining <= 64) bad();
            remaining = 9 * remaining / 10;
        }
    } else if (method != "jacobi-pcg" || plan.object().size() != 7) bad();
}

// A spilled field can exceed the workflow JSON object and byte limits.
// Validate its flat numeric array separately, retaining the original text.
void check_report(const std::string& raw, const Json& plan, const std::string& action, int status) {
    try {
        const auto begin = raw.find("\"field\"");
        if (begin == std::string::npos) throw Error("missing field");
        const auto start = raw.find_first_not_of(" \t\r\n", begin + 7);
        if (raw.at(start) != ':') throw Error("invalid field");
        const auto left = raw.find_first_not_of(" \t\r\n", start + 1);
        if (raw.at(left) != '[') throw Error("invalid field");
        const auto right = raw.find(']', left);
        if (right == std::string::npos) throw Error("invalid field");
        auto header = parse_json(raw.substr(0, left + 1) + raw.substr(right));
        if (!header.at("field").array().empty()) throw Error("invalid field");
        for (const auto& [key, value] : plan.object()) {
            const auto& actual = header.at(key);
            if (key == "rtol" ? actual.number() != value.number() : actual.dump() != value.dump())
                throw Error("receipt differs from plan");
        }
        const auto& values = header.object();
        if (values.size() != plan.object().size() + (action == "snapshot" ? 9U : 8U)
            || (action == "snapshot" && !sha(header.at("generation_sha256").str()))
            || header.at("iterations").size_value() > wf::iteration_limit
            || header.at("energy").number() < 0 || header.at("residual_norm").number() < 0
            || header.at("relative_residual").number() < 0
            || header.at("physical_review").str() != "unassessed") throw Error("invalid report");
        const bool converged = header.at("converged").boolean();
        if (header.at("reason").str() != (converged ? "converged" : "maxiter")
            || (converged && header.at("relative_residual").number() > std::nextafter(wf::tolerance, 1.))
            || (action == "verify" && converged != (status == 0))) throw Error("invalid convergence");
        const auto nodes = plan.at("nodes").size_value();
        auto position = left + 1;
        for (std::size_t i = 0; i < nodes; ++i) {
            const auto end = raw.find_first_of(",]", position);
            if (end == std::string::npos || (end == right) != (i + 1 == nodes))
                throw Error("invalid field count");
            (void)parse_json(std::string_view(raw).substr(position, end - position)).number();
            position = end + 1;
        }
    } catch (const std::logic_error&) {
        throw Error("invalid or incompatible engine receipt");
    }
}

struct Solver {
    Strings argv;
    fs::path problem, workspace;
    std::string binary, input;
    Json plan;

    Solver(const Options& args, const std::string& program) {
        auto path = resolve(args.executable == "sprezzatura-native" ? program : args.executable);
        argv.push_back(path.string());
        const bool inspect = args.command == "inspect" || args.command == "plan";
        problem = args.paths[0];
        if (!inspect) {
            problem = fs::absolute(problem);
            auto run = fs::absolute(args.paths[1]);
            // Derive the journal from the workspace name, even for run/./.
            // Preserve the final component for the solver's O_NOFOLLOW check.
            while (run != run.root_path() && (!run.has_filename() || run.filename() == "."))
                run = run.parent_path();
            if (run.filename() == "..") run = fs::canonical(run);
            workspace = fs::weakly_canonical(run.parent_path()) / run.filename();
            binary = digest(path);
        }
        auto workers = args.workers.value_or(1);
        if ((args.width && (*args.width < 1 || static_cast<std::size_t>(*args.width) > (args.spill ? wf::spill_nodes : 65536)))
            || (args.factor && (!args.width || *args.factor < 2 || *args.factor > 65536))
            || workers < 1 || workers > 32 || (workers != 1 && !args.width)
            || (args.amg && (args.spill || args.width))) throw Error("incompatible engine or problem");
        if (args.width) argv.insert(argv.end(), {"--block-size", std::to_string(*args.width)});
        if (args.factor) argv.insert(argv.end(), {"--coarse-factor", std::to_string(*args.factor)});
        if (workers != 1) argv.insert(argv.end(), {"--workers", std::to_string(workers)});
        if (args.spill) argv.emplace_back("--spill-rows");
        if (args.amg) argv.emplace_back("--amg");
        auto command = argv;
        command.insert(command.end(), {"inspect", problem.string()});
        int status{};
        try {
            plan = parse_json(invoke(std::move(command), "inspect", status));
            check_plan(plan, args);
            // A separate solver can return a valid plan for a different input.
            if (args.executable != "sprezzatura-native" && path != resolve(program)) {
                const auto submitted = wf::Problem::load_file(problem.c_str(), args.spill);
                if (plan.at("nodes").size_value() != submitted.nodes()
                    || plan.at("rows").size_value() != submitted.rows()
                    || plan.at("problem_sha256").str() != submitted.digest())
                    throw Error("plan differs from submitted problem");
            }
        } catch (const std::invalid_argument&) {
            throw Error("incompatible engine or problem");
        }
        if (!inspect) input = digest(problem);
    }

    std::pair<std::string, int> execute(const std::string& action, long iterations = 0) const {
        auto command = argv;
        command.insert(command.end(), {action, problem.string(), workspace.string()});
        Reservation guard;
        if (action != "verify" && action != "snapshot") {
            if (iterations < 0 || static_cast<std::size_t>(iterations) > wf::iteration_limit)
                throw Error("iterations must be an integer from 0 to 1000000");
            command.push_back(std::to_string(iterations));
            guard.acquire(workspace);
        }
        if (digest(argv[0]) != binary || digest(problem) != input)
            throw Error("binary or problem changed after inspection");
        int status{};
        auto raw = invoke(std::move(command), action, status);
        check_report(raw, plan, action, status);
        return {std::move(raw), status};
    }
};

struct Temporary {
    fs::path path;
    Temporary(const Temporary&) = delete;
    Temporary& operator=(const Temporary&) = delete;
    Temporary() {
        auto name = (fs::temp_directory_path() / "sdk-XXXXXX").string();
        if (!mkdtemp(name.data())) throw std::system_error(errno, std::generic_category(), "CPU probe");
        path = name;
    }
    ~Temporary() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void compare(const std::string& library, std::string_view rows, const Json& solved) {
    const auto failure = "cannot load the native v1 solver from " + library;
    std::error_code ec;
    const auto path = fs::canonical(library, ec);
    if (ec) throw Error(failure);
    std::unique_ptr<void, int(*)(void*)> handle(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL), dlclose);
    if (!handle) throw Error(failure);
    auto solve = reinterpret_cast<decltype(&wf_solve_rows_v1)>(dlsym(handle.get(), "wf_solve_rows_v1"));
    if (!solve) throw Error(failure);
    wf_report_v1 result{};
    std::array<double, 2> field{};
    if (solve(rows.data(), rows.size(), 1, 0, 1, 0, 0, field.data(), field.size(), &result))
        throw Error(std::string(result.error, strnlen(result.error, sizeof result.error)));
    if (result.nodes != 2 || result.rows != solved.at("rows").size_value()
        || result.iterations != solved.at("iterations").size_value() || result.converged != 1
        || result.residual_norm != solved.at("residual_norm").number()
        || result.relative_residual != solved.at("relative_residual").number()
        || result.energy != solved.at("energy").number() || result.rtol != wf::tolerance
        || std::string_view(result.problem_sha256, strnlen(result.problem_sha256, 65)) != solved.at("problem_sha256").str()
        || field != std::array<double, 2>{1, 3}) throw Error("shared solver differs from executable");
}
} // namespace

Json probe(const Options& options, const std::string& program) {
    constexpr std::string_view rows = "WFROWS1 1 1 2 1 1\n0 1\n1 2 2 0 -1 1 1\n";
    Temporary tmp;
    auto args = options;
    args.paths = {(tmp.path / "input.rows").string(), (tmp.path / "run").string()};
    std::ofstream file(args.paths[0]);
    file << rows;
    file.close();
    if (!file) throw Error("cannot write CPU probe");
    Solver solver(args, program);
    auto solved = parse_json(solver.execute("solve", 1).first);
    const auto correct = [](const Json& report) {
        const auto& field = report.at("field").array();
        return report.at("converged").boolean() && field.size() == 2
            && field[0].number() == 1 && field[1].number() == 3;
    };
    if (!correct(solved)) throw Error("CPU verification failed");
    // Both receipts already match the same plan, including the binary64 tolerance.
    const auto verified = parse_json(solver.execute("verify").first);
    if (!correct(verified) || verified.at("iterations").size_value() != solved.at("iterations").size_value())
        throw Error("CPU verification failed");
    for (const auto* key : {"residual_norm", "relative_residual", "energy"})
        if (verified.at(key).number() != solved.at(key).number()) throw Error("CPU verification failed");
    if (args.library) compare(*args.library, rows, solved);
    return Json(Json::Object{{"backend", solved.at("backend")}, {"precision", solved.at("precision")},
                             {"binary_sha256", Json(solver.binary)}, {"executable", Json(std::string("PASS"))},
                             {"shared_solver", Json(std::string(args.library ? "PASS" : "NOT_RUN"))}});
}

int session(const Options& args, const std::string& program) {
    Solver solver(args, program);
    if (args.command == "inspect" || args.command == "plan") {
        std::cout << solver.plan.dump() << '\n';
        return 0;
    }
    auto [raw, status] = solver.execute(args.command, args.iterations);
    raw.pop_back();
    std::cout << raw << ",\"binary_sha256\":\"" << solver.binary << "\"}\n";
    if (!std::cout.flush()) throw Error("result output failed");
    return status;
}
} // namespace sdk
