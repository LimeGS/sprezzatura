#include "evidence.hpp"

#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
    if (argc < 2 || std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h") {
        std::cout << "usage: evidence CAMPAIGN [CAMPAIGN ...]\n";
        return argc < 2 ? 2 : 0;
    }
    try {
        auto output = oracle::Json::array();
        for (int i = 1; i < argc; ++i) {
            const auto rows = evidence::rows(argv[i]);
            output.insert(output.end(), rows.begin(), rows.end());
        }
        std::cout << output.dump(-1, ' ', true) << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
