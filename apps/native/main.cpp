#include "wf/session.hpp"

#include <charconv>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {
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
    std::size_t width = 0;
    if (argc > 2 && std::string_view(argv[1]) == "--block-size") {
        width = count(argv[2]);
        if (!width) throw std::invalid_argument("zero block size");
        argc -= 2;
        argv += 2;
    }
    constexpr auto usage =
        "Optional --block-size N before the command selects multiplicative Schwarz (budget in sweeps).\n"
        "sprezzatura-native inspect|plan|canonical INPUT\n"
        "sprezzatura-native solve|resume INPUT DIRECTORY ITERATIONS\n"
        "sprezzatura-native verify INPUT DIRECTORY\n";
    const std::string_view op = argc > 1 ? argv[1] : "";
    if (op == "--help") {
        std::cout << usage;
        return 0;
    }
    const bool info = op == "inspect" || op == "plan" || op == "canonical";
    const bool verify = op == "verify";
    if ((!info && !verify && op != "solve" && op != "resume")
        || argc != (info ? 3 : verify ? 4 : 5)) throw std::invalid_argument(usage);
    auto problem = wf::Problem::parse(wf::read_problem(argv[2]));
    if (width) problem.partition(width);
    if (op == "canonical") {
        std::cout << problem.canonical();
        return 0;
    }
    std::cout << std::boolalpha << std::setprecision(17);
    auto header = [&] {
        std::cout << R"({"backend":"cpu","precision":"float64","method":")";
        if (width) std::cout << R"(multiplicative-schwarz","block_size":)" << width
                             << R"(,"blocks":)" << problem.blocks();
        else std::cout << R"(jacobi-pcg")";
        std::cout << R"(,"problem_sha256":")"
                  << wf::sha256(problem.canonical()) << R"(","nodes":)" << problem.nodes()
                  << R"(,"rows":)" << problem.rows() << R"(,"rtol":)" << wf::tolerance;
    };
    if (info) {
        header();
        std::cout << "}\n";
        return 0;
    }
    const auto budget = verify ? 0 : count(argv[4]);
    wf::Session session(argv[3], op == "solve", verify);
    if (!verify) {
        auto s = op == "solve" ? problem.initial() : session.load(problem);
        if (!width) {
            s = problem.advance(std::move(s), budget);
            session.publish(problem, s);
        } else {
            if (budget > wf::iteration_limit - s.iterations)
                throw std::invalid_argument("sweep limit exceeded");
            if (op == "solve") session.publish(problem, s);
            for (std::size_t k = 0; k < budget && !problem.verify(s).converged; ++k) {
                s = problem.advance(std::move(s), 1);
                session.publish(problem, s);
            }
        }
    }
    const auto state = session.load(problem);
    const auto report = problem.verify(state);
    header();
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
    return verify && !report.converged ? 2 : 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
