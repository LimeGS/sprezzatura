BUILD ?= build/matrix
PYTHON ?= python3.12
flags := -std=c++20 -Wall -Wextra -Werror -pedantic -fno-fast-math -Itools/qualification
src := tools/qualification

.PHONY: all test
all: $(BUILD)/check_matrix
test: $(BUILD)/matrix_test $(BUILD)/check_matrix
	@set -eu; dir=$$(mktemp -d "$(BUILD)/test.XXXXXXXX"); trap 'rm -rf "$$dir"' EXIT; \
	  for module in operation_science operation_research; do \
	    bash $(src)/operation_history.sh source "$$module" > "$$dir/$$module.py"; \
	    "$(PYTHON)" -IB -m ast -i 1 "$$dir/$$module.py" > "$$dir/$$module.ast"; \
	  done; \
	  "$<" "$$dir"

$(BUILD)/matrix.o: $(src)/matrix.cpp $(src)/matrix.hpp $(src)/native_routes.hpp $(src)/matrix.mk
	@mkdir -p "$(@D)"
	$(CXX) -O1 $(CPPFLAGS) $(CXXFLAGS) $(flags) -c $< -o "$@"
$(BUILD)/check_matrix: $(src)/check_matrix.cpp $(BUILD)/matrix.o
$(BUILD)/matrix_test: tests/unit/matrix_test.cpp $(BUILD)/matrix.o $(src)/sheet_replay.hpp
$(BUILD)/check_matrix $(BUILD)/matrix_test:
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(flags) $< $(BUILD)/matrix.o $(LDFLAGS) -lcrypto -o "$@"
