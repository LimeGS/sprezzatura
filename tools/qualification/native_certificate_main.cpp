#include "native_certificate.hpp"
#include <iostream>

int main(int argc, char** argv) {
    try {
        certificate::require(argc == 4 && std::string_view(argv[2]) == "--historical-core",
                             "usage: native_certificate BINARY --historical-core VENV");
        std::cout << certificate::check(std::filesystem::canonical(argv[1]),
                                        std::filesystem::canonical(argv[3])).dump() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
