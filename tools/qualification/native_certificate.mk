# Keep the verifier and its test independent of the candidate engine and SDK.
BUILD ?= build/certificate
src := tools/qualification/native_certificate
flags := -std=c++20 -Wall -Wextra -Werror -pedantic -fno-fast-math -ffp-contract=off

.PHONY: all test
all: $(BUILD)/native_certificate
test: $(BUILD)/native_certificate_test
	"$<" $(if $(BINARY),"$(BINARY)")

$(BUILD)/native_certificate.o: $(src).cpp $(src).hpp
	mkdir -p "$(@D)"
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(flags) -c $< -o "$@"
$(BUILD)/native_certificate: $(src)_main.cpp $(BUILD)/native_certificate.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(flags) $^ $(LDFLAGS) -lcrypto -lz -o "$@"
$(BUILD)/native_certificate_test: tests/unit/native_certificate_test.cpp $(BUILD)/native_certificate.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(flags) -Itools/qualification $^ $(LDFLAGS) -lcrypto -lz -o "$@"
