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
