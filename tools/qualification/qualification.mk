BUILD ?= build/qualification
FLAGS := -std=c++20 -Wall -Wextra -Werror -pedantic -Itools/qualification
SOURCES := tools/qualification

.PHONY: all test
all: $(BUILD)/qualification
test: all $(BUILD)/qualification_test
	@set -eu; tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	  "$(BUILD)/qualification_test" "$$tmp"

$(BUILD)/qualification.o: $(SOURCES)/qualification.cpp $(SOURCES)/sheet_replay.hpp
$(BUILD)/qualification_main.o: $(SOURCES)/qualification_main.cpp
$(BUILD)/qualification_test.o: tests/unit/qualification_test.cpp $(SOURCES)/sheet_replay.hpp
$(BUILD)/%.o: $(SOURCES)/qualification.hpp $(SOURCES)/qualification.mk
	@mkdir -p "$(@D)"
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(FLAGS) $$(pkg-config --cflags libxml-2.0) -c $(filter %.cpp,$^) -o "$@"

$(BUILD)/qualification: $(BUILD)/qualification_main.o $(BUILD)/qualification.o
$(BUILD)/qualification_test: $(BUILD)/qualification_test.o $(BUILD)/qualification.o
$(BUILD)/qualification $(BUILD)/qualification_test:
	$(CXX) $(LDFLAGS) $^ $$(pkg-config --libs libxml-2.0) -lcrypto -o "$@"
