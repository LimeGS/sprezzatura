BUILD ?= build/routes
ROUTE_FLAGS := -std=c++20 -Wall -Wextra -Werror -pedantic -Itools/qualification

.PHONY: all test
all: $(BUILD)/native_routes
test: $(BUILD)/native_routes $(BUILD)/native_inventory_test
	@set -eu; dir=$$(mktemp -d "$(BUILD)/inventory.XXXXXXXX"); trap 'rm -rf "$$dir"' EXIT; \
	  "$(BUILD)/native_routes" > "$$dir/report.json"; \
	  "$(BUILD)/native_inventory_test" "$$dir"

ROUTE_DEPS := tools/qualification/native_routes.hpp tools/qualification/native_routes.mk
$(BUILD)/native_routes: tools/qualification/native_routes.cpp $(ROUTE_DEPS)
$(BUILD)/native_inventory_test: tests/unit/native_inventory_test.cpp $(ROUTE_DEPS)
$(BUILD)/native_routes $(BUILD)/native_inventory_test:
	@mkdir -p "$(@D)"
	@$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(ROUTE_FLAGS) $< $(LDFLAGS) -o "$@"
