#include "wf/error.h"
#include "../src/solvers/error_text.hpp"
#include "wf/coarse.h"
#include "wf/solver.h"

#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
}  // namespace

int main() try {
    check(std::string(wf_last_error_v1()).empty(), "text before a failure");
    const std::string message = "prefix " + std::string(5000, 'm') + " suffix";
    char buffer[256];
    std::memset(buffer, 'x', sizeof buffer);
    wf::detail::fail(buffer, message.c_str());
    check(std::strlen(buffer) == 255 && message.compare(0, 255, buffer) == 0, "buffer is not the bounded prefix");
    check(wf_last_error_v1() == message, "complete text lost");
    check(wf::error_text(buffer) == message, "buffer was not expanded");
    // A buffer from another failure keeps its own text.
    check(wf::error_text("another failure") == "another failure", "unrelated buffer replaced");
    check(wf::error_text("") == "", "empty buffer replaced");
    wf::detail::fail(nullptr, "short");
    check(std::string(wf_last_error_v1()) == "short", "text without a buffer");
    // Each thread has its own text.
    std::string other = "unset";
    std::thread([&] { other = wf_last_error_v1(); }).join();
    check(other.empty(), "text crossed threads");
    // Exported entry points report through the same store.
    char error[256]{};
    const std::size_t shape[3]{4, 4, 4};
    std::size_t coarse[3]{};
    wf_coarse_v1* space = nullptr;
    check(wf_coarse_create_v1(shape, 0, &space, coarse, error) != 0, "invalid coarse request accepted");
    check(error[0] && wf::error_text(error) == wf_last_error_v1(), "entry point bypassed the store");
    wf_report_v1 report{};
    check(wf_solve_rows_v1(nullptr, 0, 1, 0, 1, 0, 0, nullptr, 0, &report) != 0, "invalid rows request accepted");
    check(report.error[0] && wf::error_text(report.error) == wf_last_error_v1(), "solver binding bypassed the store");
    std::cout << "error text: PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "error text: " << e.what() << '\n';
    return 1;
}
