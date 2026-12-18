// Assemble a deterministic catalog from tracked files and syntax facts.
#include <boost/locale/encoding_utf.hpp>
#include <nlohmann/json.hpp>
#include <openssl/sha.h>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <locale>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using Json = nlohmann::json;
using boost::locale::conv::utf_to_utf;
using std::string;
using std::wstring;

namespace {
using Row = std::array<string, 13>;
using Rows = std::vector<Row>;
using Usages = std::map<string, std::set<std::pair<string, string>>>;

const std::map<string, string> imports{
    {"libigl", "igl"}, {"pyyaml", "yaml"}, {"pillow", "PIL"}, {"scikit-image", "skimage"},
    {"pyjwt", "jwt"}, {"python-multipart", "multipart"}, {"cupy-cuda12x", "cupy"}};
const std::map<string, string> replacements{
    {"radix-ui", "individual Radix components / keyboard and focus E2E"},
    {"class-variance-authority", "typed variants / visual regression"},
    {"clsx", "typed class composition / CSS conflict tests"},
    {"zarr", "Studio v2 reader only / chunk and metadata parity"},
    {"uvicorn", "base server / SSE, MCP and load tests"},
    {"openapi-spec-validator", "generated-client and schema parity"},
    {"pyyaml", "optional YAML / strict JSON and legacy recipes"},
    {"tifffile", "lazy codec / array-only import and TIFXYZ roundtrip"},
    {"avf-spline-generator", "optional tracing / frozen AFV parity"},
    {"numba", "native loops / curve and clipping parity"},
    {"torch", "native solver only / decoded field parity"},
    {"psycopg", "PostgreSQL profile / migration and restore"}};

string read(const fs::path& path) {
    if (!fs::is_regular_file(path) || fs::is_symlink(path))
        throw std::runtime_error("Expected regular file: " + path.string());
    std::ifstream in(path, std::ios::binary);
    string data(fs::file_size(path), '\0');
    if (!in.read(data.data(), data.size()) || in.peek() != EOF)
        throw std::runtime_error("Cannot read stable input: " + path.string());
    return data;
}

void write(const fs::path& path, const string& data) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file << data;
    file.close();
}

string digest(const string& data) {
    unsigned char bytes[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char*>(data.data()), data.size(), bytes);
    string hex;
    for (auto b : bytes) {
        hex += "0123456789abcdef"[b >> 4];
        hex += "0123456789abcdef"[b & 15];
    }
    return hex;
}

string gzip(const string& data) {
    // Match GzipFile(filename="", mtime=0): best compression and OS unknown.
    z_stream stream{};
    gz_header header{};
    header.os = 255;
    if (deflateInit2(&stream, 9, Z_DEFLATED, MAX_WBITS + 16, 8, Z_DEFAULT_STRATEGY) != Z_OK)
        throw std::runtime_error("Cannot initialize gzip");
    string result(deflateBound(&stream, data.size()), '\0');
    stream.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(data.data()));
    stream.avail_in = data.size();
    stream.next_out = reinterpret_cast<Bytef*>(result.data());
    stream.avail_out = result.size();
    const bool done = stream.avail_in == data.size() && deflateSetHeader(&stream, &header) == Z_OK &&
                      deflate(&stream, Z_FINISH) == Z_STREAM_END;
    deflateEnd(&stream);
    if (!done) throw std::runtime_error("Cannot compress catalog");
    result.resize(stream.total_out);
    return result;
}

string csv(Rows& rows) {
    std::sort(rows.begin(), rows.end());
    string result = "owner,source,profile,kind,package,requirement,license,bytes,consumer_count,"
                    "example_consumer,import_sites,alternative_and_gate,decision\n";
    for (const auto& row : rows) {
        for (std::size_t i = 0; i < row.size(); ++i) {
            if (i) result += ',';
            const auto& field = row[i];
            if (field.find_first_of(",\"\n") == string::npos) {
                result += field;
                continue;
            }
            result += '"';
            for (char c : field) {
                if (c == '"') result += '"';
                result += c;
            }
            result += '"';
        }
        result += '\n';
    }
    return result;
}

wstring decode(const string& data) {
    return utf_to_utf<wchar_t>(data, boost::locale::conv::stop);
}

// CPython 3.12 str.isspace(), including the nonbreaking spaces omitted by C.UTF-8.
const wstring whitespace = L"\t\n\v\f\r\x1c\x1d\x1e\x1f \x85\xa0\u1680\u2000\u2001\u2002\u2003"
                           L"\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000";

std::wregex spaced_pattern(const wstring& pattern, std::wregex::flag_type flags = std::wregex::ECMAScript) {
    // Expand the classes in the pattern so captured text stays byte-for-byte intact.
    static const std::wregex space(LR"(\\s)"), nonspace(LR"(\\S)");
    auto expanded = std::regex_replace(pattern, space, L"[" + whitespace + L"]");
    return std::wregex(std::regex_replace(expanded, nonspace, L"[^" + whitespace + L"]"), flags);
}

std::vector<string> captures(const wstring& data, const std::wregex& pattern) {
    std::vector<string> values;
    for (std::wsregex_iterator it(data.begin(), data.end(), pattern), end; it != end; ++it)
        values.push_back(utf_to_utf<char>((*it)[1].str()));
    return values;
}

Json web(const wstring& data, const string& name, Usages& usages) {
    static const auto module = spaced_pattern(LR"((?:\bfrom\s*|\bimport\s*\(?\s*)["']([^"']+)["'])");
    static const auto symbol = spaced_pattern(
        LR"(^export\s+(?:default\s+)?(?:async\s+)?(?:function|const|interface|type|class)\s+(\w+))",
        std::wregex::multiline);
    static const std::wregex test(LR"(\btest(?:\.\w+)?\(["'`]([^"'\n`]+))");
    const auto values = captures(data, module);
    const std::set<string> unique(values.begin(), values.end());
    for (const auto& value : unique) {
        auto end = value.find('/');
        if (value.starts_with('@') && end != string::npos) end = value.find('/', end + 1);
        usages[value.substr(0, end)].emplace(name, "web");
    }
    return {{"imports", unique}, {"exports", captures(data, symbol)}, {"tests", captures(data, test)}};
}

Json scan(const fs::path& root, const fs::path& work, const string& owner, Usages& usages) {
    static const std::set<string> web_types{".ts", ".tsx", ".js", ".jsx", ".mjs"};
    static const std::set<string> asset_types{".ipynb", ".cu", ".cpp", ".h", ".woff2", ".png", ".jpg", ".svg"};
    static const std::set<string> manifests{"pyproject.toml", "uv.lock", "package.json", "package-lock.json",
        "MANIFEST.in", "lean-toolchain", "lake-manifest.json", "docker-compose.yml", "compose.yaml", "ubuntu-packages.txt"};
    static const auto lean = spaced_pattern(LR"(^(?:theorem|lemma|def|structure|inductive)\s+(\S+))", std::wregex::multiline);
    static const auto command = spaced_pattern(LR"(\b(?:uses:|run:|FROM|install|pytest|ruff|mypy|npm|lake)\s)");
    static const std::wregex line_break(L"[\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029]");
    Json inv;
    for (auto key : {"web", "lean", "assets", "manifests", "provenance", "automation"})
        inv[key] = Json::object();
    inv["python"] = Json::parse(read(work / (owner + ".python")));
    for (const auto& [name, entry] : inv["python"].items()) {
        for (const auto& item : entry.at("imports")) {
            const auto module = item.at(1).get<string>();
            usages[module.substr(0, module.find('.'))].emplace(name, item.at(3).get<string>());
        }
    }
    std::istringstream files(read(work / (owner + ".files")));
    string name;
    while (std::getline(files, name, '\0')) {
        const auto path = root / name;
        const auto data = read(path);
        const auto ext = path.extension().string();
        const auto base = path.filename().string();
        if (web_types.contains(ext)) inv["web"][name] = web(decode(data), name, usages);
        if (ext == ".lean") inv["lean"][name] = captures(decode(data), lean);
        if (name.starts_with("provenance/") && ext == ".json") inv["provenance"][name] = Json::parse(data);
        if (asset_types.contains(ext) || name.find("/_vendor/") != string::npos || name.find("/_native/") != string::npos)
            inv["assets"][name] = {{"bytes", data.size()}, {"sha256", digest(data)}};
        const bool automation = name.starts_with(".github/workflows/") || name.find("Dockerfile") != string::npos;
        if (manifests.contains(base) || automation || name.starts_with("provenance/") || name.starts_with("docker/"))
            inv["manifests"][name] = digest(data);
        if (automation || base == "Makefile") {
            const auto text = decode(data);
            auto& commands = inv["automation"][name] = Json::array();
            for (std::wsregex_token_iterator it(text.begin(), text.end(), line_break, -1), end; it != end; ++it) {
                const auto line = it->str();
                if (!std::regex_search(line, command)) continue;
                const auto first = line.find_first_not_of(whitespace);
                commands.push_back(utf_to_utf<char>(line.substr(first, line.find_last_not_of(whitespace) - first + 1)));
            }
        }
    }
    return inv;
}

void dependencies(const fs::path& root, const fs::path& work, const string& owner, Json& inv, Usages& usages, Rows& rows) {
    const auto project = Json::parse(read(work / (owner + ".project")));
    const auto& meta = project.at("project");
    for (auto key : {"name", "version", "scripts", "requires-python", "optional-dependencies"})
        inv["distribution"][key] = meta.value(key, Json(nullptr));
    auto& drift = inv["drift"] = Json::array();
    auto add = [&](const string& source, const string& profile, const string& kind,
                   const string& name, const string& spec, const string& license = "unknown") {
        string key = name;
        for (auto& c : key) c = c == '_' ? '-' : std::tolower(static_cast<unsigned char>(c));
        string index = key;
        std::replace(index.begin(), index.end(), '-', '_');
        if (kind.starts_with("npm")) index = name;
        if (imports.contains(key)) index = imports.at(key);
        const auto& hits = usages[index];
        std::set<string> consumers, sites;
        for (const auto& [file, site] : hits) {
            consumers.insert(file);
            sites.insert(site);
        }
        string joined;
        for (const auto& site : sites) joined += (joined.empty() ? "" : "|") + site;
        rows.push_back({owner, source, profile, kind, name, spec, license, "unknown", std::to_string(consumers.size()),
            hits.empty() ? "" : hits.begin()->first, joined,
            replacements.contains(key) ? replacements.at(key) : "retain / clean profile test and product parity", "NOT_RUN"});
    };
    Json profiles = {{"runtime", meta.at("dependencies")}, {"build", project.at("build-system").at("requires")}};
    profiles.update(meta.at("optional-dependencies"));
    static const std::wregex requirement(LR"(^[\w.-]+)");
    for (const auto& [profile, specs] : profiles.items()) {
        for (const auto& value : specs.get_ref<const Json::array_t&>()) {
            const auto spec = value.get<string>();
            const auto text = decode(spec);
            std::wsmatch match;
            if (!std::regex_search(text, match, requirement))
                throw std::runtime_error("Unsupported requirement in pyproject.toml: " + spec);
            add("pyproject.toml", profile, "python-direct", utf_to_utf<char>(match.str()), spec);
        }
    }
    if (owner == "core") {
        const string source = "lean-verification/lean-toolchain";
        auto toolchain = read(root / source);
        toolchain.erase(toolchain.find_last_not_of(" \t\r\n") + 1);
        toolchain.erase(0, toolchain.find_first_not_of(" \t\r\n"));
        add(source, "verification", "toolchain", "lean", toolchain);
        return;
    }
    const auto lock = Json::parse(read(work / "lock"));
    int pinned = 0;
    for (const auto& pkg : lock.at("package").get_ref<const Json::array_t&>()) {
        Json record = Json::object();
        for (auto key : {"name", "version", "dependencies", "optional-dependencies", "resolution-markers"})
            if (pkg.contains(key)) record[key] = pkg.at(key);
        inv["uv_packages"].push_back(record);
        if (pkg.at("name") == meta.at("name")) {
            ++pinned;
            if (pkg.at("version") != meta.at("version"))
                drift.push_back("uv.lock " + pkg.at("version").get<string>() + " != manifest " + meta.at("version").get<string>());
        } else {
            add("uv.lock", "all-markers", "python-lock", pkg.at("name"), pkg.at("version"));
        }
    }
    if (pinned != 1) throw std::runtime_error("Expected one Studio package in uv.lock");
    const auto web = root / "apps/web";
    const auto package = Json::parse(read(web / "package.json"));
    const auto modules = Json::parse(read(web / "package-lock.json")).at("packages");
    inv["npm_scripts"] = package.at("scripts");
    inv["npm_packages"] = modules;
    for (auto key : {"name", "version", "dependencies", "devDependencies"})
        if (modules.at("").value(key, Json(nullptr)) != package.value(key, Json(nullptr)))
            drift.push_back(string("npm root mismatch: ") + key);
    for (auto scope : {"dependencies", "devDependencies"})
        for (const auto& [name, version] : package.at(scope).items())
            add("apps/web/package.json", scope, "npm-direct", name, version,
                modules.at("node_modules/" + name).value("license", "unknown"));
    for (const auto& [path, pkg] : modules.items()) {
        if (path.empty()) continue;
        constexpr std::string_view directory = "node_modules/";
        const auto prefix = path.rfind(directory);
        if (prefix == string::npos) throw std::runtime_error("Invalid npm package path: " + path);
        add("apps/web/package-lock.json", pkg.value("dev", false) ? "dev" : "production", "npm-lock",
            path.substr(prefix + directory.size()), pkg.at("version"), pkg.value("license", "unknown"));
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 4) return 2;
    // Match Unicode word boundaries independently of the caller's locale.
    std::locale::global(std::locale("C.UTF-8"));
    const fs::path work = argv[1];
    Json inventory, summary;
    Rows rows;
    for (const string owner : {"core", "studio"}) {
        const fs::path root = argv[owner == "core" ? 2 : 3];
        Usages usages;
        auto& inv = inventory[owner] = scan(root, work, owner, usages);
        dependencies(root, work, owner, inv, usages, rows);
        std::size_t tests = 0;
        for (const auto& item : inv.at("python")) tests += item.at("tests").size();
        summary["components"][owner] = {{"python_files", inv.at("python").size()},
                                        {"test_definitions", tests}, {"drift", inv.at("drift")}};
    }
    const auto data = inventory.dump(-1, ' ', true);
    const auto table = csv(rows);
    write(work / "catalog.json", data);
    write(work / "catalog.json.gz", gzip(data));
    write(work / "dependencies.csv", table);
    summary["scope"] = "static inventory only";
    summary["catalog_sha256"] = digest(data);
    summary["dependencies_sha256"] = digest(table);
    // Keep the original single-line summary's comma and colon spacing.
    auto line = summary.dump(0, ' ', true);
    for (std::size_t i = 1; i < line.size(); ++i)
        if (line[i] == '\n' && line[i - 1] == ',') line[i] = ' ';
    std::erase(line, '\n');
    std::cout << line << '\n';
    return !std::cout.flush();
} catch (const std::exception& error) {
    std::cerr << "catalog: " << error.what() << '\n';
    return 1;
}
