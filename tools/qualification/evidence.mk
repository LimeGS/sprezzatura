# Link only the independent rational reference. No candidate solver is required.
BUILD ?= build/evidence
ORACLES ?= tools/oracles
EVIDENCE_FLAGS := -std=c++20 -Wall -Wextra -Wpedantic -Werror -fno-fast-math -ffp-contract=off \
	-I$(ORACLES) -Itools/qualification -DFIXTURES='"$(CURDIR)/tests/fixtures/oracle"' \
	-DSOURCE_LOCK='"$(CURDIR)/provenance/sources.lock.json"'
REFERENCE_OBJECTS := $(BUILD)/common.o $(BUILD)/exact.o

.PHONY: all test
all: $(BUILD)/evidence
test: $(BUILD)/evidence $(BUILD)/evidence_test
	@TMPDIR="$(abspath $(BUILD))" "$(BUILD)/evidence_test" "$(abspath $(BUILD))/evidence"

$(BUILD)/%.o: $(ORACLES)/%.cpp $(ORACLES)/common.hpp $(ORACLES)/exact.hpp tools/qualification/evidence.mk
	@mkdir -p "$(@D)"
	@$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(EVIDENCE_FLAGS) -c $< -o "$@"
$(BUILD)/evidence: tools/qualification/evidence.cpp
$(BUILD)/evidence_test: tests/unit/evidence_test.cpp
$(BUILD)/evidence $(BUILD)/evidence_test: tools/qualification/evidence.hpp $(REFERENCE_OBJECTS)
	@$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(EVIDENCE_FLAGS) $(filter %.cpp,$^) $(REFERENCE_OBJECTS) $(LDFLAGS) -lcrypto -o "$@"
