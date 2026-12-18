#include "native_routes.hpp"
#include <iostream>

int main(int argc, char** argv) {
    try {
        routes::require(argc <= 2, "usage: native_routes [ROOT]");
        std::cout << routes::audit(argc == 2 ? argv[1] : ".").dump(2, ' ', true) << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
