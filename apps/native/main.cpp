#include "wf/session.hpp"

#include <charconv>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <utility>

int main(int argc, char** argv) try {
    constexpr auto usage =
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
    const auto problem = wf::Problem::parse(wf::read_problem(argv[2]));
    if (op == "canonical") {
        std::cout << problem.canonical();
        return 0;
    }
    std::cout << std::boolalpha << std::setprecision(17);
    auto header = [&] {
        std::cout << R"({"backend":"cpu","precision":"float64","method":"jacobi-pcg","problem_sha256":")"
                  << wf::sha256(problem.canonical()) << R"(","nodes":)" << problem.nodes()
                  << R"(,"rows":)" << problem.rows() << R"(,"rtol":)" << wf::tolerance;
    };
    if (info) {
        header();
        std::cout << "}\n";
        return 0;
    }
    std::size_t budget = 0;
    if (!verify) {
        std::string_view arg = argv[4];
        const auto end = arg.data() + arg.size();
        auto [ptr, err] = std::from_chars(arg.data(), end, budget);
        if (err != std::errc{} || ptr != end || budget > wf::iteration_limit)
            throw std::invalid_argument("invalid iteration budget");
    }
    wf::Session session(argv[3], op == "solve", verify);
    if (!verify) {
        auto s = op == "solve" ? problem.initial() : session.load(problem);
        s = problem.advance(std::move(s), budget);
        session.publish(problem, s);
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
