# Invoke from the repository root. BUILD names the matching workflow build.
BUILD ?= build/cpp
BIN ?= build/benchmarks
CXXFLAGS ?= -O2
CPPFLAGS += -Iengine/include -Ibenchmarks
LDLIBS += -lcrypto -pthread
WORKFLOW = $(BUILD)/engine/src/workflow/libwf_workflow.a $(BUILD)/libwf_cpu.a
REFERENCE = $(BIN)/common.o $(BIN)/exact.o

.PHONY: all check check-stages check-workflow
all: $(addprefix $(BIN)/,paired row_storage spill_scale coarse fields bench tiles_e2)

$(BIN):
	mkdir -p "$@"

$(BIN)/%: benchmarks/%.cpp benchmarks/bench.hpp benchmarks/paired.hpp | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 "$<" $(LDLIBS) -o "$@"

$(BIN)/%.o: tools/oracles/%.cpp tools/oracles/common.hpp tools/oracles/exact.hpp | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 -ffp-contract=off -DFIXTURES='"tests/fixtures/oracle"' -c "$<" -o "$@"

SCHWARZ = $(addprefix $(BIN)/,coarse row_storage spill_scale bench_coarse_test)
$(SCHWARZ): CPPFLAGS += -Itools/oracles
$(BIN)/coarse $(BIN)/bench_coarse_test: LDLIBS := $(REFERENCE) $(LDLIBS)
$(BIN)/row_storage $(BIN)/spill_scale: LDLIBS := $(BIN)/common.o $(LDLIBS)

$(BIN)/bench: tools/repo/bench.cpp benchmarks/bench.hpp benchmarks/stages.hpp $(WORKFLOW) | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 "$<" $(WORKFLOW) $(LDLIBS) -lz -ldl -o "$@"

$(BIN)/tiles_e2: benchmarks/tiles_e2.hpp
$(BIN)/fields $(BIN)/tiles_e2 $(BIN)/turns: $(WORKFLOW)
$(BIN)/fields $(BIN)/tiles_e2 $(BIN)/turns: LDLIBS := $(WORKFLOW) $(LDLIBS) -lz -ldl

$(BIN)/bench_paired_test: tests/unit/bench_paired_test.cpp benchmarks/paired.cpp benchmarks/paired.hpp benchmarks/bench.hpp | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 "$<" $(LDLIBS) -o "$@"

$(BIN)/bench_test: tests/unit/bench_test.cpp benchmarks/stages.hpp benchmarks/bench.hpp | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 "$<" $(LDLIBS) -o "$@"

$(BIN)/tiles_e2_test: tests/unit/tiles_e2_test.cpp benchmarks/tiles_e2.hpp benchmarks/paired.hpp benchmarks/bench.hpp | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 "$<" $(LDLIBS) -o "$@"

$(BIN)/bench_coarse_test: tests/unit/bench_coarse_test.cpp benchmarks/coarse.cpp benchmarks/paired.hpp benchmarks/bench.hpp | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 "$<" $(LDLIBS) -o "$@"

$(SCHWARZ): benchmarks/schwarz.hpp $(BIN)/common.o
$(BIN)/coarse $(BIN)/bench_coarse_test: $(BIN)/exact.o

check: $(BIN)/bench_paired_test $(BIN)/bench_test $(BIN)/tiles_e2_test $(BIN)/bench_coarse_test
	"$(BIN)/bench_paired_test"
	"$(BIN)/bench_test"
	"$(BIN)/tiles_e2_test"
	"$(BIN)/bench_coarse_test"

check-stages: $(BIN)/bench
	bash tests/scripts/bench-stages.sh "$(BIN)/bench"

$(BIN)/bench_fault.so: tests/unit/bench_fault.cpp engine/include/wf/field.h | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 -shared -fPIC "$<" -ldl -o "$@"

check-workflow: all check-stages $(BIN)/bench_fault.so
	bash tests/scripts/bench-workflow.sh "$(BIN)" "$(BUILD)"

# Opt-in pure-fibres 34.56 um Paris4 Ribbon-Schwarz solver (requires Eigen3 and SuiteSparse CHOLMOD).
EIGEN_INC ?= /usr/include/eigen3
SUITESPARSE_INC ?= /usr/include/suitesparse
$(BIN)/paris4_ribbon_schwarz: benchmarks/paris4/ribbon_schwarz.cpp $(WORKFLOW) | $(BIN)
	$(CXX) $(CPPFLAGS) -Ibenchmarks/paris4/ring34z33.Ym2tf6G7 -isystem $(EIGEN_INC) -isystem $(SUITESPARSE_INC) $(CXXFLAGS) -std=c++20 -ffp-contract=off -fopenmp "$<" $(WORKFLOW) -lcholmod $(LDLIBS) -lz -ldl -o "$@"

# Opt-in global 3D geometric multigrid PCG + Huber solver (CPU OpenMP reference).
$(BIN)/paris4_wsm_ridge_global: benchmarks/paris4/wsm_ridge_global.cpp benchmarks/paris4/wsm_ridge_common.hpp | $(BIN)
	$(CXX) -Ibenchmarks/paris4 -isystem $(EIGEN_INC) -isystem $(SUITESPARSE_INC) $(CXXFLAGS) -std=c++20 -fopenmp "$<" -lcholmod -o "$@"

# Opt-in CUDA global 3D geometric multigrid PCG + Huber solver (libcudart only).
NVCC ?= $(if $(wildcard /usr/local/cuda/bin/nvcc),/usr/local/cuda/bin/nvcc,nvcc)
CUDA_ARCH ?= -arch=native
$(BIN)/paris4_wsm_ridge_global_cuda: benchmarks/paris4/wsm_ridge_global_cuda.cu benchmarks/paris4/wsm_ridge_common.hpp benchmarks/paris4/wsm_ridge_bands.hpp benchmarks/paris4/wsm_ridge_ingest.hpp benchmarks/paris4/wsm_ridge_ext_cuda.cuh | $(BIN)
	$(NVCC) -O3 -std=c++20 $(CUDA_ARCH) -Ibenchmarks/paris4 -Xcompiler "-Wall -Wextra -Werror -fopenmp" -lgomp -lpthread "$<" -o "$@"

# Opt-in blind 3-turn physical validation and audit harness (C++20, zero Python).
$(BIN)/paris4_validate_scroll_physical: benchmarks/paris4/validate_scroll_physical.cpp benchmarks/paris4/wsm_ridge_common.hpp $(WORKFLOW) | $(BIN)
	$(CXX) $(CPPFLAGS) -Ibenchmarks/paris4 $(CXXFLAGS) -std=c++20 -fopenmp "$<" $(WORKFLOW) $(LDLIBS) -lz -ldl -o "$@"

# Read-only, crop-scale H/V interface experiment. No change to tracking or production defaults.
$(BIN)/hv_boundaries: benchmarks/hv_boundaries/main.cpp benchmarks/hv_boundaries/profile.hpp $(WORKFLOW) | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 "$<" $(WORKFLOW) $(LDLIBS) -lz -ldl -o "$@"

$(BIN)/hv_boundaries_test: tests/unit/hv_boundaries_test.cpp benchmarks/hv_boundaries/profile.hpp | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 "$<" -o "$@"

.PHONY: check-hv
check-hv: $(BIN)/hv_boundaries_test
	"$(BIN)/hv_boundaries_test"

$(BIN)/recto_native: benchmarks/hv_boundaries/recto_native.cpp $(WORKFLOW) | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 "$<" $(WORKFLOW) $(LDLIBS) -lcurl -lz -ldl -o "$@"
