BUILD ?= build/inventory
.PHONY: all test
all: $(BUILD)/science_inventory
test: all
	@BUILD="$(BUILD)" bash tests/unit/science_inventory_test.sh

$(BUILD)/science_inventory: tools/repo/science_inventory.cpp tools/qualification/native_routes.hpp tools/repo/science_inventory.mk
	@mkdir -p "$(@D)"
	@$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 -Wall -Wextra -Werror -pedantic $< $(LDFLAGS) -lcrypto -o "$@"
