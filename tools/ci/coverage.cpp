// Merge gcov counts by canonical source and line. A line executed in any object is covered.
#include <nlohmann/json.hpp>

#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string_view>

namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;

namespace {
struct Counts {
    std::size_t covered = 0, total = 0;

    double percent() const {
        if (!total) return 0;
        // Round the binary64 ratio to two decimal places before applying the threshold.
        const auto ratio = 100.0 * static_cast<double>(covered) / static_cast<double>(total);
        char text[16];
        auto end = std::to_chars(text, text + sizeof(text), ratio, std::chars_format::fixed, 2);
        return std::stod(std::string(text, end.ptr));
    }

    Json report() const {
        return {{"lines_covered", covered}, {"lines_total", total}, {"line_coverage_pct", percent()}};
    }
};

using Coverage = std::map<std::string, std::map<std::int64_t, bool>>;

void merge(const Json& doc, const fs::path& root, Coverage& files) {
    for (const auto& file : doc.at("files").get_ref<const Json::array_t&>()) {
        const auto& name = file.at("file").get_ref<const std::string&>();
        if (name.find('\0') != std::string::npos) throw std::runtime_error("NUL in gcov path");
        const auto rel = fs::weakly_canonical(root / name).lexically_relative(root).string();
        if (rel.starts_with("engine/tests/") || rel.starts_with("engine/fuzz/") ||
            !(rel.starts_with("engine/") || rel.starts_with("apps/native/")) ||
            !(rel.ends_with(".h") || rel.ends_with(".hpp") || rel.ends_with(".c") || rel.ends_with(".cpp")))
            continue;
        auto& lines = files[rel];
        for (const auto& line : file.at("lines").get_ref<const Json::array_t&>()) {
            const auto& number = line.at("line_number");
            const auto& count = line.at("count");
            if (!number.is_number_integer() || !count.is_number_integer())
                throw std::runtime_error("expected integer gcov line and count");
            if (number > 0) lines[number.get<std::int64_t>()] |= count > 0;
        }
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 6) return 2;
    const fs::path root = argv[1];
    const auto objects = std::stoul(argv[3]);
    std::size_t end;
    const auto threshold = std::stod(argv[4], &end);
    if (end != std::string_view(argv[4]).size() || !(0 <= threshold && threshold <= 100))
        throw std::runtime_error("expected minimum line coverage between 0 and 100");
    Coverage files;
    std::string payload;
    for (std::size_t i = 0; i < objects; ++i) {
        if (!std::getline(std::cin, payload, '\0') || std::cin.eof())
            throw std::runtime_error("incomplete gcov output");
        if (payload.find_first_not_of(" \r\n\t") != std::string::npos)
            merge(Json::parse(payload), root, files);
    }
    if (std::cin.peek() != EOF) throw std::runtime_error("unexpected gcov output");
    Counts total;
    std::map<std::string, Counts> buckets;
    for (const auto& [rel, lines] : files) {
        const auto from = rel.starts_with("engine/src/") ? 11 : rel.find('/') + 1;
        auto& bucket = buckets[rel.substr(0, rel.find('/', from))];
        for (const auto& [number, hit] : lines) {
            ++bucket.total;
            ++total.total;
            bucket.covered += hit;
            total.covered += hit;
        }
    }
    if (!total.total) throw std::runtime_error("Zero executable source lines recorded in gcov coverage data");
    Json report = {{"tool", argv[2]}, {"gcda_files", objects}, {"files_measured", files.size()}};
    report.update(total.report());
    for (const auto& [key, counts] : buckets) report["per_directory"][key] = counts.report();
    const auto text = report.dump(2) + "\n";
    const fs::path output = argv[5];
    if (!output.empty()) {
        if (output.has_parent_path()) fs::create_directories(output.parent_path());
        std::ofstream out(output);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out << text;
        out.close();
    }
    std::cout << text;
    const auto pct = total.percent();
    if (pct < threshold) {
        std::cerr << std::fixed << std::setprecision(2) << "[FAIL] Line coverage " << pct
                  << "% is below threshold " << threshold << "%\n";
        return 1;
    }
    std::cout << std::fixed << std::setprecision(2) << "[PASS] Line coverage " << pct
              << "% (" << total.covered << "/" << total.total << " lines >= " << threshold << "%)\n";
    return !std::cout.flush();
} catch (const std::exception& e) {
    std::cerr << "Coverage check failed: " << e.what() << '\n';
    return 1;
}
