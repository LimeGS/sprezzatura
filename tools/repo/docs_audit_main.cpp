#include "docs_audit.hpp"

#include <iostream>
#include <string_view>

int main(int argc, char** argv) try {
    const std::string_view option = argc > 1 ? argv[1] : "";
    docs::Errors errors;
    if (argc == 1) errors = docs::sources();
    else if (argc == 3 && option == "--site") errors = docs::site(argv[2]);
    else if (argc == 2 && option.starts_with("--site=")) errors = docs::site(option.substr(7));
    else {
        const bool help = argc == 2 && (option == "--help" || option == "-h");
        (help ? std::cout : std::cerr) << "usage: docs-audit [--site SITE]\n"
            "Check native shell examples, documentation indexes and rendered site links.\n";
        return help ? 0 : 2;
    }
    for (const auto& error : errors) std::cout << error << '\n';
    return errors.empty() ? 0 : 1;
} catch (const std::exception& error) {
    std::cerr << "docs-audit: " << error.what() << '\n';
    return 1;
}
