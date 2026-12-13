#include "factor.hpp"

#include <cuda_runtime_api.h>
#include <cudss.h>

#include <stdexcept>
#include <string>

namespace wf::slim_probe {
namespace {
void check(cudssStatus_t status, const char* name) {
    if (status != CUDSS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(name) + " failed with cuDSS status " + std::to_string(int(status)));
}

}  // namespace

struct Factor::State {
    cudssHandle_t handle = nullptr;
    cudssConfig_t config = nullptr;
    cudssData_t data = nullptr;
    cudssMatrix_t a = nullptr, x = nullptr, b = nullptr;

    ~State() {
        if (a) cudssMatrixDestroy(a);
        if (x) cudssMatrixDestroy(x);
        if (b) cudssMatrixDestroy(b);
        if (data) cudssDataDestroy(handle, data);
        if (config) cudssConfigDestroy(config);
        if (handle) cudssDestroy(handle);
    }

    void execute(cudssPhase_t phase) {
        check(cudssExecute(handle, phase, config, data, a, x, b), "execute");
        if (cudaStreamSynchronize(nullptr) != cudaSuccess) throw std::runtime_error("cuDSS stream failed");
        int info = -1;
        size_t written = 0;
        check(cudssDataGet(handle, data, CUDSS_DATA_INFO, &info, sizeof(info), &written), "data info");
        if (written != sizeof(info) || info != 0)
            throw std::runtime_error("cuDSS numerical failure at phase " + std::to_string(int(phase)));
    }
};

Factor::Factor(int n, int nnz, int* ptr, int* cols, double* values, double* rhs, double* solution)
    : state(std::make_unique<State>()) {
    auto& f = *state;
    check(cudssCreate(&f.handle), "create");
    check(cudssSetStream(f.handle, nullptr), "stream");
    check(cudssConfigCreate(&f.config), "config");
    int deterministic = 1;
    check(cudssConfigSet(f.config, CUDSS_CONFIG_DETERMINISTIC_MODE, &deterministic, sizeof(deterministic)),
          "deterministic mode");
    check(cudssDataCreate(f.handle, &f.data), "data");
    check(cudssMatrixCreateCsr(&f.a, n, n, nnz, ptr, nullptr, cols, values,
                               CUDA_R_32I, CUDA_R_32I, CUDA_R_64F, CUDSS_MTYPE_SPD,
                               CUDSS_MVIEW_UPPER, CUDSS_BASE_ZERO), "matrix");
    check(cudssMatrixCreateDn(&f.x, n, 1, n, solution, CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR), "solution");
    check(cudssMatrixCreateDn(&f.b, n, 1, n, rhs, CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR), "rhs");
    f.execute(CUDSS_PHASE_ANALYSIS);
}

Factor::~Factor() = default;

void Factor::solve() {
    state->execute(CUDSS_PHASE_FACTORIZATION);
    state->execute(CUDSS_PHASE_SOLVE);
}
}  // namespace wf::slim_probe
