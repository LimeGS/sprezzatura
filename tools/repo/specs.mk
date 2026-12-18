# Repository-only verifier. ICU supplies Unicode properties, case folding and regex.
SPEC_SOURCES := tools/repo/specs.cpp tools/repo/specs_main.cpp tests/unit/specs_test.cpp
SPEC_OBJECTS := $(patsubst %.cpp,build/repo/%.o,$(notdir $(SPEC_SOURCES)))
SPEC_FLAGS := -std=c++20 -Wall -Wextra -Werror -pedantic -Itools/repo
SPEC_LIBS := icu-i18n libcrypto nlohmann_json

build/repo/specs: $(SPEC_OBJECTS)
	@$(CXX) $(LDFLAGS) $^ $$(pkg-config --libs $(SPEC_LIBS)) -o "$@"
build/repo/specs_test.o: tests/unit/specs_test.cpp
build/repo/specs.o: tools/repo/specs.cpp
build/repo/specs_main.o: tools/repo/specs_main.cpp
$(SPEC_OBJECTS): tools/repo/specs.hpp tools/repo/specs.mk
	@mkdir -p "$(@D)"
	@pkg-config --print-errors --exists $(SPEC_LIBS)
	@$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(SPEC_FLAGS) $$(pkg-config --cflags $(SPEC_LIBS)) -c "$(filter %.cpp,$^)" -o "$@"

.PHONY: spec-check spec-trace spec-selftest
spec-check spec-trace spec-selftest: build/repo/specs
	@$< $(patsubst spec-%,%,$@)
