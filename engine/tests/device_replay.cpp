// Replay two independent field blocks on the same or different devices.
// This tests the public ABI, not the throughput of a full Schwarz sweep.
#include "wf/field.h"
#include <openssl/evp.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <future>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Solver = decltype(&wf_field_solve_v1);
using Vector = std::vector<double>;
void check(bool success, const char* message) {
    if (!success) throw std::runtime_error(message);
}
struct Library {
    void* handle;
    explicit Library(const char* file) : handle(dlopen(file, RTLD_NOW | RTLD_LOCAL)) {
        if (!handle) throw std::runtime_error(dlerror());
    }
    Library(const Library&) = delete;
    ~Library() { dlclose(handle); }
    Solver get(bool single) const {
        auto f = dlsym(handle, single ? "wf_field_solve_fp32_v1" : "wf_field_solve_v1");
        check(f, "missing field symbol");
        return reinterpret_cast<Solver>(f);
    }
};

struct Result {
    Vector field;
    wf_field_report_v1 report{};
    double max_error = 0;
    std::string digest() const {
        std::array<unsigned char, 32> bytes{};
        unsigned count = 0;
        check(EVP_Digest(field.data(), field.size()*sizeof(double), bytes.data(), &count,
                         EVP_sha256(), nullptr) == 1 && count == bytes.size(), "cannot hash field");
        std::ostringstream stream;
        for (auto byte : bytes)
            stream << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(byte);
        return stream.str();
    }
};
constexpr std::size_t nx = 32, ny = 24, nz = 16, n = nx*ny*nz;
Result solve(Solver solver, int device, bool single, int block) {
    Vector target(n*3), weights(n,1), fixed(n,NAN), exact(n);
    // The six faces prescribe a harmonic affine solution. All free equations
    // reduce to 6*u_i minus the sum of the six neighbouring values.
    for (std::size_t i = 0; i < n; ++i) {
        const auto x = i%nx, y = i/nx%ny, z = i/(nx*ny);
        exact[i] = (x + 2.0*y - 3.0*z + 10*block)/128;
        if (!x || !y || !z || x+1==nx || y+1==ny || z+1==nz) fixed[i] = exact[i];
    }
    wf_field_input_v1 in{};
    in.shape_zyx[0] = nz; in.shape_zyx[1] = ny; in.shape_zyx[2] = nx;
    in.nodes = n;
    for (auto& h : in.spacing_xyz) h = 1;
    in.target_xyz = target.data(); in.weights = weights.data(); in.fixed = fixed.data();
    in.device = device; in.rtol = single ? 2e-6 : 1e-11; in.maxiter = 1000;
    Result result{Vector(n)};
    auto& u = result.field;
    auto& r = result.report;
    char error[256]{};
    check(solver(&in,u.data(),n,&r,error)==0, error);
    check(r.converged==1 && r.iterations && r.iterations<=in.maxiter &&
          std::isfinite(r.residual_scale) && r.residual_scale>0 &&
          std::isfinite(r.residual_norm) && r.residual_norm>=0 &&
          r.residual_norm <= in.rtol*r.residual_scale, "invalid convergence report");
    double sum = 0, rhs = 0;
    for (std::size_t i = 0; i < n; ++i) {
        check(std::isfinite(u[i]), "non-finite output");
        result.max_error = std::max(result.max_error, std::abs(u[i]-exact[i]));
        if (std::isfinite(fixed[i])) {
            check(u[i]==fixed[i], "anchor drift");
            continue;
        }
        double residual = 6*u[i], b = 0;
        for (auto j : {i-1,i+1,i-nx,i+nx,i-nx*ny,i+nx*ny}) {
            residual -= u[j];
            if (std::isfinite(fixed[j])) b += fixed[j];
        }
        sum += residual*residual;
        rhs += b*b;
    }
    check(std::abs(std::sqrt(rhs)-r.residual_scale)<=1e-12*std::sqrt(rhs),
          "right-hand side norm mismatch");
    check(std::sqrt(sum) <= in.rtol*std::sqrt(rhs), "independent residual exceeds tolerance");
    check(result.max_error <= (single ? 1.58e-4 : 1e-9), "analytic error exceeds tolerance");
    return result;
}
using Batch = std::array<Result,2>;
void replay(const Library& lib, int devices, bool single, const Batch* cpu) {
    const auto solver = lib.get(single);
    auto run = [&](int block) { return solve(solver,devices ? block%devices : -1,single,block); };
    const auto start = Clock::now();
    Batch first{run(0),run(1)};
    const auto ready = Clock::now();
    const auto batch = [&]() -> Batch {
        if (devices < 2) return {run(0),run(1)};
        auto second = std::async(std::launch::async,run,1);
        return {run(0),second.get()};
    };
    Batch last;
    constexpr int trials = 3;
    for (int t=0;t<trials;++t) {
        last = batch();
        for (int i=0;i<2;++i) {
            const auto& a = first[i].report;
            const auto& b = last[i].report;
            check(a.iterations==b.iterations && a.residual_norm==b.residual_norm &&
                  a.residual_scale==b.residual_scale &&
                  std::memcmp(first[i].field.data(),last[i].field.data(),n*sizeof(double))==0,
                  "non-deterministic field or convergence report");
        }
    }
    const auto stop = Clock::now();
    double difference = 0;
    if (cpu) for (int i=0;i<2;++i) for (std::size_t j=0;j<n;++j)
        difference = std::max(difference,std::abs(last[i].field[j]-(*cpu)[i].field[j]));
    check(difference <= (single ? 1.58e-4 : 1e-9), "CPU/CUDA mismatch");
    using Ms = std::chrono::duration<double,std::milli>;
    std::cout << std::setprecision(17) << R"({"cuda_devices":)" << devices
              << R"(,"bits":)" << (single?32:64) << R"(,"nodes_per_block":)" << n
              << R"(,"warmup_ms":)" << Ms(ready-start).count()
              << R"(,"trials":)" << trials << R"(,"mean_batch_ms":)" << Ms(stop-ready).count()/trials
              << R"(,"max_abs_cpu":)" << difference << R"(,"max_abs_exact":)"
              << std::max(last[0].max_error,last[1].max_error)
              << R"(,"sha256":[")" << last[0].digest() << R"(",")" << last[1].digest() << "\"]}\n";
}
} // namespace

int main(int argc, char** argv) try {
    check(argc==2 || (argc==4 && (std::string(argv[3])=="1" || std::string(argv[3])=="2")),
          "usage: device_replay CPU_LIBRARY [CUDA_LIBRARY 1|2]");
    Library cpu(argv[1]);
    for (bool single : {false,true}) replay(cpu,0,single,nullptr);
    if (argc==4) {
        Library cuda(argv[2]);
        for (bool single : {false,true}) {
            Batch reference{solve(cpu.get(single),-1,single,0),solve(cpu.get(single),-1,single,1)};
            replay(cuda,1,single,&reference);
            if (*argv[3]=='2') {
                replay(cuda,2,single,&reference);
                for (int block : {0,1})
                    check(solve(cuda.get(single),0,single,block).digest() ==
                          solve(cuda.get(single),1,single,block).digest(), "device hashes differ");
            }
        }
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
