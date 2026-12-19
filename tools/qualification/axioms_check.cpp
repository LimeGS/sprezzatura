#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using std::string;
using Names = std::set<string>;

string read(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot read " + path.string());
    std::ostringstream text;
    text << input.rdbuf();
    return text.str();
}

string strip_comments_and_strings(const string& source) {
    std::ostringstream out;
    for (size_t i = 0; i < source.size();) {
        if (source.compare(i, 2, "--") == 0) {
            size_t end = source.find('\n', i);
            if (end == string::npos) end = source.size();
            out << ' ' << string(std::count(source.begin() + i, source.begin() + end, '\n'), '\n');
            i = end;
        } else if (source.compare(i, 2, "/-") == 0) {
            int depth = 1;
            size_t end = i + 2;
            while (depth) {
                size_t open = source.find("/-", end);
                size_t close = source.find("-/", end);
                if (close == string::npos) throw std::runtime_error("unclosed Lean comment");
                if (open != string::npos && open < close) {
                    ++depth;
                    end = open + 2;
                } else {
                    --depth;
                    end = close + 2;
                }
            }
            out << ' ' << string(std::count(source.begin() + i, source.begin() + end, '\n'), '\n');
            i = end;
        } else if (source[i] == '"') {
            size_t end = i + 1;
            while (end < source.size()) {
                if (source[end] == '\\') end += 2;
                else if (source[end++] == '"') break;
            }
            if (end > source.size() || source[end - 1] != '"') throw std::runtime_error("unclosed Lean string");
            out << ' ' << string(std::count(source.begin() + i, source.begin() + end, '\n'), '\n');
            i = end;
        } else {
            out << source[i++];
        }
    }
    return out.str();
}

Names declared_theorems(const string& source) {
    const string code = strip_comments_and_strings(source);
    const std::regex private_word(R"(\bprivate\b)");
    if (std::regex_search(code, private_word)) throw std::runtime_error("private declarations require explicit inventory review");
    const std::regex declaration(R"(\b(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_']*)(?=\s|[({:]))");
    const std::regex keyword(R"(\b(?:theorem|lemma)\b)");
    using It = std::sregex_iterator;
    std::vector<std::smatch> declarations;
    for (It it(code.begin(), code.end(), declaration), end; it != end; ++it) declarations.push_back(*it);
    size_t keywords = 0;
    for (It it(code.begin(), code.end(), keyword), end; it != end; ++it) ++keywords;
    if (declarations.size() != keywords) throw std::runtime_error("unsupported theorem declaration syntax");
    if (declarations.empty()) return {};
    const std::regex namespace_re(R"(\bnamespace\s+(\S+))");
    const std::regex end_re(R"(\bend\s+(WindingPilot(?:\.[A-Za-z0-9_']+)*)\b)");
    std::vector<std::smatch> namespaces, ends;
    for (It it(code.begin(), code.end(), namespace_re), end; it != end; ++it) namespaces.push_back(*it);
    for (It it(code.begin(), code.end(), end_re), end; it != end; ++it) ends.push_back(*it);
    if (namespaces.size() != 1 || ends.size() != 1) throw std::runtime_error("expected one WindingPilot namespace with an explicit end");
    const string name = namespaces[0][1].str();
    static const Names allowed = {"WindingPilot", "WindingPilot.Galerkin", "WindingPilot.Residual", "WindingPilot.Consensus",
                                  "WindingPilot.Energy", "WindingPilot.Schwarz", "WindingPilot.GroupedEnergy",
                                  "WindingPilot.Optimality", "WindingPilot.DualBound", "WindingPilot.Arrival",
                                  "WindingPilot.Owned", "WindingPilot.Robust", "WindingPilot.ResidualAccuracy",
                                  "WindingPilot.Resistance"};
    if (!allowed.contains(name) || ends[0][1].str() != name)
        throw std::runtime_error("unexpected or mismatched namespace");
    const auto ns_start = namespaces[0].position(0);
    const auto ns_end = ns_start + namespaces[0].length(0);
    const auto end_start = ends[0].position(0);
    const auto end_end = end_start + ends[0].length(0);
    (void)end_end;
    Names result;
    for (const auto& item : declarations) {
        const auto pos = item.position(0);
        if (!(pos > ns_end && pos + item.length(0) < end_start))
            throw std::runtime_error("theorem outside the supported namespace");
        result.insert(name + "." + item[1].str());
    }
    return result;
}

string trim(const string& value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == string::npos) return {};
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

void parse_audit(const string& output, const Names& expected) {
    static const std::regex record(R"('([A-Za-z0-9_.']+)' (?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms))");
    static const Names allowed = {"propext", "Classical.choice", "Quot.sound"};
    std::set<string> results;
    size_t cursor = 0;
    for (std::sregex_iterator it(output.begin(), output.end(), record), end; it != end; ++it) {
        const auto pos = it->position(0);
        if (trim(output.substr(cursor, pos - cursor)).size()) throw std::runtime_error("unrecognized audit output");
        const string name = (*it)[1].str();
        if (!results.insert(name).second) throw std::runtime_error("duplicate audit record: " + name);
        std::stringstream axioms((*it)[2].str());
        for (string item; std::getline(axioms, item, ',');) {
            item = trim(item);
            if (!item.empty() && !allowed.contains(item))
                throw std::runtime_error(name + ": forbidden transitive axioms " + item);
        }
        cursor = pos + it->length();
    }
    if (trim(output.substr(cursor)).size()) throw std::runtime_error("unrecognized audit output");
    if (results != expected) throw std::runtime_error("audit inventory mismatch");
}

int run(const std::filesystem::path& root, const std::filesystem::path& output, const std::filesystem::path& errors) {
    Names expected;
    static const std::regex expected_re(R"(^#print axioms (WindingPilot(?:\.[A-Za-z0-9_']+)+)\s*$)");
    std::istringstream audit(read(root / "WindingPilot/Audit.lean"));
    for (string line; std::getline(audit, line);) {
        if (line.ends_with('\r')) line.pop_back();
        std::smatch match;
        if (std::regex_match(line, match, expected_re)) expected.insert(match[1].str());
    }
    Names declared;
    for (const auto& entry : std::filesystem::directory_iterator(root / "WindingPilot")) {
        if (entry.path().extension() != ".lean") continue;
        for (const auto& item : declared_theorems(read(entry.path()))) declared.insert(item);
    }
    if (declared.empty() || declared != expected) throw std::runtime_error("audit inventory differs from declarations");
    const string diagnostics = trim(read(errors));
    if (!diagnostics.empty()) throw std::runtime_error("unexpected Lean diagnostics: " + diagnostics);
    parse_audit(read(output), expected);
    std::cout << "axioms: PASS (" << expected.size() << " declarations)\n";
    return 0;
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 4) return 2;
    return run(argv[1], argv[2], argv[3]);
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
