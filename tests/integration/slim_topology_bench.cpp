// Host-only microbenchmark. Compile separately against the two source trees.
#include "solver.cpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <sys/resource.h>

namespace wf::slim_probe {
void solve_device(const wf_slim_input_v1&, const Mesh&, wf_slim_output_v1&, Clock::time_point) {
    std::abort();
}
}

int main(int argc, char** argv) {
    using namespace wf::slim_probe;
    const int k = argc == 2 ? std::atoi(argv[1]) : 0;
    if (k < 1 || k > 2048) return 2;
    Mesh m{};
    m.n = (k+1)*(k+1);
    m.nf = 2*k*k;
    std::vector<int> faces;
    faces.reserve(3*m.nf);
    for (int y = 0; y < k; ++y)
        for (int x = 0; x < k; ++x) {
            const int v = y*(k+1)+x;
            faces.insert(faces.end(),{v,v+1,v+k+2,v,v+k+2,v+k+1});
        }
    const auto start = Clock::now();
    topology(faces.data(),m);
    const auto seconds = elapsed(start);
    rusage stats{};
    if (getrusage(RUSAGE_SELF,&stats)) return 1;
    std::cerr << seconds << ' ' << stats.ru_maxrss << '\n';
    for (auto* v : {&m.offsets,&m.refs,&m.rows,&m.cols,&m.csr,&m.rhs_offsets,&m.rhs_refs}) {
        const std::uint64_t n = v->size();
        std::cout.write(reinterpret_cast<const char*>(&n),sizeof(n));
        std::cout.write(reinterpret_cast<const char*>(v->data()),n*sizeof(int));
    }
    return std::cout ? 0 : 1;
}
