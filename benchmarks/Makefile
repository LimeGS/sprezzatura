# Invoke from the repository root. BUILD names the matching workflow build.
BUILD ?= build/cpp
BIN ?= build/benchmarks
CXXFLAGS ?= -O2
CPPFLAGS += -Iengine/include -Ibenchmarks
LDLIBS += -lcrypto -pthread
WORKFLOW = $(BUILD)/engine/src/workflow/libwf_workflow.a $(BUILD)/libwf_cpu.a

.PHONY: all check check-stages
all: $(addprefix $(BIN)/,paired row_storage spill_scale coarse fields bench)

$(BIN):
	mkdir -p "$@"

$(BIN)/%: benchmarks/%.cpp benchmarks/bench.hpp benchmarks/paired.hpp | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 "$<" $(LDLIBS) -o "$@"

$(BIN)/bench: tools/repo/bench.cpp benchmarks/bench.hpp benchmarks/stages.hpp $(WORKFLOW) | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 "$<" $(WORKFLOW) $(LDLIBS) -lz -ldl -o "$@"

$(BIN)/fields: $(WORKFLOW)
$(BIN)/fields: LDLIBS := $(WORKFLOW) $(LDLIBS) -lz -ldl

$(BIN)/bench_paired_test: tests/unit/bench_paired_test.cpp benchmarks/paired.cpp benchmarks/paired.hpp benchmarks/bench.hpp | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 "$<" $(LDLIBS) -o "$@"

$(BIN)/bench_test: tests/unit/bench_test.cpp benchmarks/stages.hpp benchmarks/bench.hpp | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 "$<" $(LDLIBS) -o "$@"

check: $(BIN)/bench_paired_test $(BIN)/bench_test
	"$(BIN)/bench_paired_test"
	"$(BIN)/bench_test"

check-stages: $(BIN)/bench
	bash tests/scripts/bench-stages.sh "$(BIN)/bench"
