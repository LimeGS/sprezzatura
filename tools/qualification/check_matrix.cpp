#include "matrix.hpp"

#include <iostream>

int main(int argc, char** argv) {
    try {
        if (argc != 7) throw std::runtime_error("expected evidence directory and five Git identities");
        for (int i = 2; i < argc; ++i) {
            const std::string id = argv[i];
            if (id.size() != 40 || id.find_first_not_of("0123456789abcdef") != std::string::npos)
                throw std::runtime_error("invalid Git identity");
        }
        const matrix::Json trees = {{"core", argv[3]}, {"engine", argv[4]},
                                    {"application", argv[5]}, {"studio", argv[6]}};
        const auto gaps = matrix::gaps(argv[1], "studio/deploy/candidate", argv[2], trees);
        std::cout << matrix::Json{{"outstanding", gaps}}.dump() << '\n';
        return gaps.empty() ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << "check-matrix: " << error.what() << '\n';
        return 1;
    }
}
