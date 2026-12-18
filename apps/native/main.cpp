#include "wf/session.hpp"

#include <atomic>
#include <cerrno>
#include <charconv>
#include <csignal>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <locale>
#include <new>
#include <signal.h>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>

#ifdef SPREZZATURA_SDK
#include <pthread.h>
#include <system_error>
#endif

namespace {
#ifndef SPREZZATURA_SDK
std::atomic<int> stopped{0};
static_assert(std::atomic<int>::is_always_lock_free);
bool install_signal(int number, void (*handler)(int)) {
    struct sigaction action{};
    action.sa_handler = handler;
    (void)sigemptyset(&action.sa_mask);
    return ::sigaction(number, &action, nullptr) == 0;
}

// A second signal ends the process at once. Committed generations stay valid.
void request_stop(int number) {
    const int saved_errno = errno;
    if (stopped.exchange(number, std::memory_order_relaxed)) {
        install_signal(number, SIG_DFL);
        (void)::raise(number);
    }
    errno = saved_errno;
}

#else
// A closed event pipe must not terminate the host. Block SIGPIPE only on
// this thread for the write and consume only a newly generated signal.
class EventPipeGuard {
    sigset_t pipe_{}, saved_{};
    bool pending_ = false;

public:
    EventPipeGuard() {
        (void)sigemptyset(&pipe_);
        (void)sigaddset(&pipe_, SIGPIPE);
        if (int rc = pthread_sigmask(SIG_BLOCK, &pipe_, &saved_))
            throw std::system_error(rc, std::generic_category(), "block event SIGPIPE");
        sigset_t pending{};
        pending_ = sigpending(&pending) != 0 || sigismember(&pending, SIGPIPE);
    }
    EventPipeGuard(const EventPipeGuard&) = delete;
    EventPipeGuard& operator=(const EventPipeGuard&) = delete;
    void consume_if_broken() const {
        sigset_t pending{};
        if (errno == EPIPE && !pending_ && !sigpending(&pending) && sigismember(&pending, SIGPIPE)) {
            int number = 0;
            (void)sigwait(&pipe_, &number);
        }
    }
    ~EventPipeGuard() { (void)pthread_sigmask(SIG_SETMASK, &saved_, nullptr); }
};
#endif

std::size_t count(std::string_view text, std::size_t limit = wf::iteration_limit) {
    std::size_t value = 0;
    const auto end = text.data() + text.size();
    auto [ptr, err] = std::from_chars(text.data(), end, value);
    if (err != std::errc{} || ptr != end || value > limit)
        throw std::invalid_argument("invalid budget or block size");
    return value;
}
}  // namespace

static int run_prepared(int argc, char** argv, std::ostream& out, const std::atomic<int>& stop) {
    auto finish = [&](int status = 0) {
        if (!out.flush()) throw std::runtime_error("result output failed");
        return status;
    };
    std::size_t width = 0, workers = 0, factor = 0;
    bool spill = false, events = false, amg = false;
    while (argc > 2) {
        const std::string_view flag(argv[1]);
        if (flag == "--spill-rows" || flag == "--events" || flag == "--amg") {
            auto& toggle = flag == "--events" ? events : flag == "--amg" ? amg : spill;
            if (toggle) throw std::invalid_argument("duplicate option");
            toggle = true;
            --argc;
            ++argv;
            continue;
        }
        if (flag != "--coarse-factor" && flag != "--workers" && flag != "--block-size") break;
        auto& option = flag == "--coarse-factor" ? factor : flag == "--workers" ? workers : width;
        if (option) throw std::invalid_argument("duplicate option");
        option = count(argv[2], flag == "--block-size" ? wf::spill_nodes : wf::iteration_limit);
        if (!option) throw std::invalid_argument("zero option value");
        argc -= 2;
        argv += 2;
    }
    if (amg && (spill || width || workers || factor))
        throw std::invalid_argument("--amg requires resident PCG");
    if (workers && !width) throw std::invalid_argument("--workers requires --block-size");
    if (factor && !width) throw std::invalid_argument("--coarse-factor requires --block-size");
    constexpr auto usage =
        "Optional --amg selects resident smoothed-aggregation PCG on grounded graphs.\n"
        "Optional --coarse-factor N (2..65536) adds a trilinear Galerkin solve before each sweep.\n"
        "Optional --spill-rows pages rows and vectors for Jacobi PCG or Schwarz (up to 16777216 nodes).\n"
        "Optional --workers N (1..32) enables guarded Schwarz batches. Use schedule INPUT to list exclusive batch ends.\n"
        "Optional --block-size N before the command selects multiplicative Schwarz (budget in sweeps).\n"
        "sprezzatura-native inspect|plan|canonical INPUT\n"
        "Optional --events publishes each PCG iteration or Schwarz sweep and logs to stderr.\n"
        "sprezzatura-native solve|resume|resume-to INPUT DIRECTORY ITERATIONS\n"
        "sprezzatura-native seed INPUT DIRECTORY WFSEED1\n"
        "sprezzatura-native restart INPUT SOURCE GENERATION NEW_DIRECTORY\n"
        "sprezzatura-native verify|snapshot INPUT DIRECTORY\n";
    const std::string_view op = argc > 1 ? argv[1] : "";
    if (op == "--help") {
        out << usage;
        return finish();
    }
    const bool info = op == "schedule" || op == "inspect" || op == "plan" || op == "canonical";
    const bool verify = op == "verify";
    const bool seed = op == "seed";
    const bool restart = op == "restart";
    const bool transfer = seed || restart;
    const bool read_only = verify || op == "snapshot";
    if ((!info && !read_only && !transfer && op != "solve" && op != "resume" && op != "resume-to")
        || argc != (info ? 3 : read_only ? 4 : restart ? 6 : 5)) throw std::invalid_argument(usage);
    if (events && (info || read_only || transfer))
        throw std::invalid_argument("--events requires solve or resume");
#ifndef SPREZZATURA_SDK
    if (!info && !read_only && !transfer) {
        if (!install_signal(SIGINT, request_stop)
            || !install_signal(SIGTERM, request_stop)
            || (events && !install_signal(SIGPIPE, SIG_IGN)))
            throw std::runtime_error("cannot register solver signals");
    }
#endif
    auto problem = wf::Problem::load_file(argv[2], spill);
    if (amg) problem.use_amg();
    if (width) problem.partition(width, workers ? workers : 1, factor);
    if (op == "schedule") {
        if (!width) throw std::invalid_argument("schedule requires --block-size");
        out << R"({"blocks":)" << problem.blocks() << R"(,"batch_ends":[)";
        for (std::size_t i = 0; i < problem.batch_count(); ++i)
            out << (i ? "," : "") << problem.batch_end(i);
        out << "]}\n";
        return finish();
    }
    if (op == "canonical") {
        problem.write_canonical(out);
        return finish();
    }
    out << std::boolalpha << std::setprecision(17);
    auto header = [&] {
        out << R"({"backend":"cpu","precision":"float64","method":")";
        if (width) out << R"(multiplicative-schwarz","block_size":)" << width
                       << R"(,"blocks":)" << problem.blocks();
        else if (amg) out << R"(amg-pcg","amg_levels":)" << problem.amg_levels();
        else out << R"(jacobi-pcg")";
        if (factor) out << R"(,"coarse_factor":)" << factor;
        out << R"(,"problem_sha256":")"
            << problem.digest() << R"(","nodes":)" << problem.nodes()
            << R"(,"rows":)" << problem.rows() << R"(,"rtol":)" << wf::tolerance;
    };
    if (info) {
        header();
        out << "}\n";
        return finish();
    }
    auto budget = read_only || transfer ? 0 : count(argv[4]);
    std::unique_ptr<wf::Session> source;
    std::size_t previous = 0;
    if (restart) {
        namespace fs = std::filesystem;
        source = std::make_unique<wf::Session>(argv[3], false, true);
        auto target = fs::absolute(argv[5]);
        if (!target.has_filename()) target = target.parent_path();
        auto parent = fs::canonical(target.parent_path());
        for (;;) {
            if (fs::equivalent(parent, argv[3]))
                throw std::invalid_argument("restart destination inside source");
            if (parent == parent.root_path()) break;
            parent = parent.parent_path();
        }
    }
    wf::Session session(restart ? argv[5] : argv[3], op == "solve" || transfer, read_only);
    auto execute = [&]<class S>() {
        if (!read_only) {
            auto s = [&]() {
                if constexpr (std::is_same_v<S, wf::PagedState>) {
                    if (restart) return source->restart_paged(problem, argv[4], previous);
                    if (seed) return problem.seed_paged(argv[4]);
                    return op == "solve" ? problem.initial_paged() : session.load_paged(problem);
                } else {
                    if (restart) return source->restart(problem, argv[4], previous);
                    if (seed) return problem.seed(argv[4]);
                    return op == "solve" ? problem.initial() : session.load(problem);
                }
            }();
            if (op == "resume-to") {
                if (budget < s.iterations) throw std::invalid_argument("target precedes committed cursor");
                budget -= s.iterations;
            }
            if (budget > wf::iteration_limit - s.iterations)
                throw std::invalid_argument("iteration limit exceeded");
            // A first-step failure must leave a recoverable generation even for
            // ordinary PCG. Never emit an event for the starting cursor.
            const bool journal = width || events;
            auto published = s.iterations;
            if (op == "solve" || transfer) session.publish(problem, s);
            auto commit = [&](const S& state) {
                if (state.iterations == published) return;
                const auto generation = session.publish(problem, state);
                published = state.iterations;
                if (events) {
                    const char* event = width ? "SweepCommitted" : "IterationCommitted";
                    // Format on private storage. Imbuing a stream over the host's
                    // stderr buffer would also change that buffer's locale.
                    std::ostringstream line;
                    line.imbue(std::locale::classic());
                    line << R"({"event":")" << event << R"(","iterations":)" << published
                         << R"(,"problem_sha256":")" << problem.digest()
                         << R"(","generation_sha256":")" << generation << "\"}\n";
                    if (!line) throw std::runtime_error("committed step notification failed");
                    std::ostream progress(std::cerr.rdbuf());
#ifdef SPREZZATURA_SDK
                    EventPipeGuard guard;
                    errno = 0;
#endif
                    progress << line.str() << std::flush;
                    if (!progress) {
#ifdef SPREZZATURA_SDK
                        guard.consume_if_broken();
#endif
                        throw std::runtime_error("committed step notification failed");
                    }
                }
            };
            s = problem.advance_until(std::move(s), budget, [&](const S& current) {
                if (journal) commit(current);
                return stop.load() != 0;
            });
            commit(s);
        }
        std::string generation;
        const auto state = [&]() {
            if constexpr (std::is_same_v<S, wf::PagedState>)
                return session.load_paged(problem, &generation);
            else return session.load(problem, &generation);
        }();
        const auto report = problem.verify(state);
        header();
        if (restart) out << R"(,"source_generation_sha256":")" << argv[4]
                         << R"(","source_iterations":)" << previous;
        if (restart || op == "snapshot") out << R"(,"generation_sha256":")" << generation << '"';
        out << R"(,"iterations":)" << state.iterations
            << R"(,"residual_norm":)" << report.residual_norm
            << R"(,"relative_residual":)" << report.relative_residual
            << R"(,"energy":)" << report.energy
            << R"(,"converged":)" << report.converged
            << R"(,"reason":")" << (report.converged ? "converged" : "maxiter")
            << R"(","physical_review":"unassessed","field":[)";
        for (std::size_t i = 0; i < problem.nodes(); ++i)
            out << (i ? "," : "") << state.field[i];
        out << "]}\n";
        if (const auto number = stop.load()) return finish(128 + number);
        return finish(verify && !report.converged ? 2 : 0);
    };
    if (spill) return execute.operator()<wf::PagedState>();
    return execute.operator()<wf::State>();
}

#ifdef SPREZZATURA_SDK
// Let the workflow SDK classify exceptions and own the result and stop flag.
int prepared_sdk(int argc, char** argv, std::ostream& out, const std::atomic<int>& stop) {
    return run_prepared(argc, argv, out, stop);
}
#else
static int run_cli(int argc, char** argv) try {
    return run_prepared(argc, argv, std::cout, stopped);
} catch (const std::bad_alloc& error) {
    std::cerr << "out of memory (" << error.what() << ")\n";
    return 1;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
} catch (...) {
    std::cerr << "unknown failure\n";
    return 1;
}

#ifdef WF_EMBED_PREPARED
int prepared_main(int argc, char** argv) { return run_cli(argc, argv); }
#elif defined(WF_SDK_CONSOLE)
int sdk_console(int argc, char** argv);
int main(int argc, char** argv) {
    if (argc > 1 && std::string_view(argv[1]) == "sdk")
        return sdk_console(argc, argv);
    return run_cli(argc, argv);
}
#else
int main(int argc, char** argv) { return run_cli(argc, argv); }
#endif
#endif
