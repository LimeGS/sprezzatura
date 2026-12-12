#include "wf/session.hpp"

#include <atomic>
#include <charconv>
#include <csignal>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {
std::atomic<int> stopped{0};
static_assert(std::atomic<int>::is_always_lock_free);
void request_stop(int number) { stopped.store(number, std::memory_order_relaxed); }

std::size_t count(std::string_view text) {
    std::size_t value;
    const auto end = text.data() + text.size();
    auto [ptr, err] = std::from_chars(text.data(), end, value);
    if (err != std::errc{} || ptr != end || value > wf::iteration_limit)
        throw std::invalid_argument("invalid budget or block size");
    return value;
}
}  // namespace

int main(int argc, char** argv) try {
    std::size_t width = 0, workers = 0, factor = 0;
    bool spill = false, events = false;
    while (argc > 2) {
        const std::string_view flag(argv[1]);
        if (flag == "--spill-rows" || flag == "--events") {
            auto& toggle = flag == "--events" ? events : spill;
            if (toggle) throw std::invalid_argument("duplicate option");
            toggle = true;
            --argc;
            ++argv;
            continue;
        }
        if (flag != "--coarse-factor" && flag != "--workers" && flag != "--block-size") break;
        auto& option = flag == "--coarse-factor" ? factor : flag == "--workers" ? workers : width;
        if (option) throw std::invalid_argument("duplicate option");
        option = count(argv[2]);
        if (!option) throw std::invalid_argument("zero option value");
        argc -= 2;
        argv += 2;
    }
    if (workers && !width) throw std::invalid_argument("--workers requires --block-size");
    if (factor && !width) throw std::invalid_argument("--coarse-factor requires --block-size");
    constexpr auto usage =
        "Optional --coarse-factor N (2..65536) adds a trilinear Galerkin solve before each sweep.\n"
        "Optional --spill-rows uses an anonymous file for sparse rows.\n"
        "Optional --workers N (1..32) enables guarded Schwarz batches. Use schedule INPUT to list exclusive batch ends.\n"
        "Optional --block-size N before the command selects multiplicative Schwarz (budget in sweeps).\n"
        "sprezzatura-native inspect|plan|canonical INPUT\n"
        "Optional --events emits one stderr JSON record per published Schwarz sweep.\n"
        "sprezzatura-native solve|resume|resume-to INPUT DIRECTORY ITERATIONS\n"
        "sprezzatura-native verify|snapshot INPUT DIRECTORY\n";
    const std::string_view op = argc > 1 ? argv[1] : "";
    if (op == "--help") {
        std::cout << usage;
        return 0;
    }
    const bool info = op == "schedule" || op == "inspect" || op == "plan" || op == "canonical";
    const bool verify = op == "verify";
    const bool read_only = verify || op == "snapshot";
    if ((!info && !read_only && op != "solve" && op != "resume" && op != "resume-to")
        || argc != (info ? 3 : read_only ? 4 : 5)) throw std::invalid_argument(usage);
    if (events && (!width || info || read_only))
        throw std::invalid_argument("--events requires a Schwarz solve or resume");
    auto problem = wf::Problem::parse(wf::read_problem(argv[2]), spill);
    if (width) problem.partition(width, workers ? workers : 1, factor);
    if (op == "schedule") {
        if (!width) throw std::invalid_argument("schedule requires --block-size");
        std::cout << R"({"blocks":)" << problem.blocks() << R"(,"batch_ends":[)";
        std::size_t index = 0;
        for (auto end : problem.batch_ends()) std::cout << (index++ ? "," : "") << end;
        std::cout << "]}\n";
        return 0;
    }
    if (op == "canonical") {
        problem.write_canonical(std::cout);
        return 0;
    }
    std::cout << std::boolalpha << std::setprecision(17);
    auto header = [&] {
        std::cout << R"({"backend":"cpu","precision":"float64","method":")";
        if (width) std::cout << R"(multiplicative-schwarz","block_size":)" << width
                             << R"(,"blocks":)" << problem.blocks();
        else std::cout << R"(jacobi-pcg")";
        if (factor) std::cout << R"(,"coarse_factor":)" << factor;
        std::cout << R"(,"problem_sha256":")"
                  << problem.digest() << R"(","nodes":)" << problem.nodes()
                  << R"(,"rows":)" << problem.rows() << R"(,"rtol":)" << wf::tolerance;
    };
    if (info) {
        header();
        std::cout << "}\n";
        return 0;
    }
    auto budget = read_only ? 0 : count(argv[4]);
    wf::Session session(argv[3], op == "solve", read_only);
    if (!read_only) {
        auto s = op == "solve" ? problem.initial() : session.load(problem);
        if (op == "resume-to") {
            if (budget < s.iterations) throw std::invalid_argument("target precedes committed cursor");
            budget -= s.iterations;
        }
        if (!width) {
            s = problem.advance(std::move(s), budget);
            session.publish(problem, s);
        } else {
            if (budget > wf::iteration_limit - s.iterations)
                throw std::invalid_argument("sweep limit exceeded");
            if (std::signal(SIGINT, request_stop) == SIG_ERR
                || std::signal(SIGTERM, request_stop) == SIG_ERR)
                throw std::runtime_error("cannot register stop signals");
            if (op == "solve") session.publish(problem, s);
            for (std::size_t k = 0; k < budget && !stopped.load() && !problem.verify(s).converged; ++k) {
                if (stopped.load()) break;  // A stop may arrive during the full residual check.
                s = problem.advance(std::move(s), 1);
                const auto generation = session.publish(problem, s);
                if (events) {
                    std::cerr << R"({"event":"SweepCommitted","iterations":)" << s.iterations
                              << R"(,"problem_sha256":")" << problem.digest()
                              << R"(","generation_sha256":")" << generation << "\"}\n";
                    if (!std::cerr) throw std::runtime_error("committed sweep notification failed");
                }
            }
        }
    }
    std::string generation;
    const auto state = session.load(problem, &generation);
    const auto report = problem.verify(state);
    header();
    if (op == "snapshot") std::cout << R"(,"generation_sha256":")" << generation << '"';
    std::cout << R"(,"iterations":)" << state.iterations
              << R"(,"residual_norm":)" << report.residual_norm
              << R"(,"relative_residual":)" << report.relative_residual
              << R"(,"energy":)" << report.energy
              << R"(,"converged":)" << report.converged
              << R"(,"reason":")" << (report.converged ? "converged" : "maxiter")
              << R"(","physical_review":"unassessed","field":[)";
    for (std::size_t i = 0; i < problem.nodes(); ++i)
        std::cout << (i ? "," : "") << state.field[i];
    std::cout << "]}\n";
    if (const auto number = stopped.load()) return 128 + number;
    return verify && !report.converged ? 2 : 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
