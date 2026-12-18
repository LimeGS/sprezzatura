#include "common.hpp"

#include <cerrno>
#include <charconv>
#include <cmath>
#include <fstream>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <fcntl.h>
#include <openssl/evp.h>
#include <sys/wait.h>
#include <unistd.h>

namespace oracle {
void require(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}

std::string read(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    require(file.good(), "cannot read " + path.string());
    std::ostringstream data;
    data << file.rdbuf();
    require(!file.bad(), "read failed: " + path.string());
    return data.str();
}

void write(const fs::path& path, const std::string& data) {
    std::ofstream file(path, std::ios::binary);
    file << data;
    file.close();
    require(!file.fail(), "cannot write " + path.string());
}

std::string sha(const std::string& data) {
    unsigned char bytes[32];
    require(EVP_Digest(data.data(), data.size(), bytes, nullptr, EVP_sha256(), nullptr) == 1,
            "SHA-256 failed");
    std::string digest;
    constexpr char hex[] = "0123456789abcdef";
    for (unsigned char byte : bytes) {
        digest += hex[byte >> 4];
        digest += hex[byte & 15];
    }
    return digest;
}

double number(const Json& value) {
    require(value.is_number() && std::isfinite(value.get<double>()), "invalid numeric value");
    return value.get<double>();
}

Values numbers(const Json& values, size_t count) {
    require(values.is_array() && values.size() == count, "wrong field dimensions");
    Values result;
    for (const auto& value : values) result.push_back(number(value));
    return result;
}

double l2(const Values& values) {
    return std::sqrt(std::inner_product(values.begin(), values.end(), values.begin(), 0.0));
}

void check_convergence(const Json& report, const Values& residual, double scale) {
    const double length = l2(residual);
    require(std::isfinite(length) && report.at("converged") == (length <= rtol * scale),
            "convergence contradicts global residual");
}

void check_publication(const fs::path& dir, const std::string& digest) {
    require(read(dir / "CURRENT") == digest && sha(read(dir / digest)) == digest,
            "published generation changed");
}

void check_solver(const Json& report, const std::string& method, const std::string& identity,
                  int nodes, size_t rows) {
    require(report.value("backend", Json{}) == "cpu" && report.value("precision", Json{}) == "float64" &&
            report.value("method", Json{}) == method && report.value("problem_sha256", Json{}) == identity &&
            report.value("nodes", Json{}) == nodes && report.value("rows", Json{}) == rows &&
            report.value("rtol", Json{}) == rtol, "native identity mismatch");
}

Workspace::Workspace() {
    auto pattern = (fs::absolute(fs::temp_directory_path()) / "sp-oracle-XXXXXX").string();
    require(mkdtemp(pattern.data()), "cannot create workspace");
    root = pattern;
}

Workspace::~Workspace() {
    std::error_code ec;
    fs::remove_all(root, ec);
}

Json parse_receipt(const std::string& data) {
    using Event = Json::parse_event_t;
    std::vector<std::set<std::string>> keys;
    return Json::parse(data, [&](int, Event event, Json& value) {
        if (event == Event::object_start) keys.emplace_back();
        if (event == Event::object_end) keys.pop_back();
        if (event == Event::key) {
            // The parser has decoded JSON escapes. All receipt schemas use ASCII keys.
            const auto& key = value.get_ref<const std::string&>();
            for (unsigned char c : key) require(c < 128, "non-ASCII receipt key");
            require(keys.back().insert(key).second, "duplicate JSON key");
        }
        return true;
    });
}

Json Workspace::invoke(Args args) const {
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    const auto pid = fork();
    require(pid >= 0, "fork failed");
    if (!pid) {
        if (chdir(root.c_str()) != 0) _exit(126);
        const int fd = open("stdout", O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
        if (fd < 0 || dup2(fd, STDOUT_FILENO) < 0) _exit(126);
        if (fd != STDOUT_FILENO) close(fd);
        execv(argv[0], argv.data());
        _exit(127);
    }
    int status;
    pid_t waited;
    do { waited = waitpid(pid, &status, 0); } while (waited < 0 && errno == EINTR);
    require(waited == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0,
            "command failed: " + args.front());
    return parse_receipt(read(root / "stdout"));
}

Checkpoint decode(const fs::path& root, const std::string& header, size_t count) {
    const auto digest = read(root / "CURRENT");
    require(digest.size() == 64 && digest.find_first_not_of("0123456789abcdef") == std::string::npos,
            "invalid checkpoint pointer");
    Checkpoint out;
    out.payload = read(root / digest);
    require(sha(out.payload) == digest, "corrupt checkpoint");
    std::istringstream lines(out.payload);
    std::string line;
    require(std::getline(lines, line) && line == header, "checkpoint identity mismatch");
    for (auto row : {&out.field, &out.residual, &out.direction}) {
        require(bool(std::getline(lines, line)), "incomplete checkpoint");
        std::istringstream stream(line);
        std::string token;
        while (stream >> token) {
            double value;
            const auto end = token.data() + token.size();
            const auto result = std::from_chars(token.data(), end, value);
            require(result.ec == std::errc{} && result.ptr == end && std::isfinite(value),
                    "invalid checkpoint value");
            row->push_back(value);
        }
        require(row->size() == count, "checkpoint dimensions differ");
    }
    require(!std::getline(lines, line), "extra checkpoint rows");
    return out;
}

Checkpoint generation(const fs::path& root, const std::string& prefix, size_t count,
                      const Json& report, int budget, int minimum) {
    const auto& cursor = report.at("iterations");
    require(cursor.is_number_integer() && number(cursor) >= minimum && number(cursor) <= budget,
            "invalid iteration cursor");
    auto state = decode(root, prefix + " " + cursor.dump(), count);
    require(numbers(report.at("field"), count) == state.field, "checkpoint and reported field differ");
    return state;
}
} // namespace oracle
