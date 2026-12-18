// Independent C-NUM-010 reference. The candidate supplies only process outputs.
#include "native_certificate.hpp"

#include <bit>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <set>
#include <sstream>
#include <sys/wait.h>
#include <unistd.h>

#include <boost/multiprecision/cpp_int.hpp>
#include <openssl/sha.h>
#include <zlib.h>

namespace certificate {
using std::to_string;
using Rational = boost::multiprecision::cpp_rational;
using Vector = vector<Rational>;

void require(bool condition, const string& message) {
    if (!condition) throw std::runtime_error(message);
}

Workspace::Workspace() {
    auto pattern = (fs::absolute(fs::temp_directory_path()) / "witness.XXXXXX").string();
    require(mkdtemp(pattern.data()) != nullptr, "cannot create proof workspace");
    root = pattern;
}

Workspace::~Workspace() {
    std::error_code ec;
    fs::remove_all(root, ec);
}

string digest(const string& data) {
    unsigned char hash[SHA256_DIGEST_LENGTH];
    require(SHA256(reinterpret_cast<const unsigned char*>(data.data()), data.size(), hash),
            "SHA-256 failed");
    std::ostringstream out;
    for (unsigned byte : hash) out << std::hex << std::setfill('0') << std::setw(2) << byte;
    return out.str();
}

string read(const fs::path& path) {
    require(fs::is_regular_file(fs::symlink_status(path)), "expected regular file: " + path.string());
    std::ifstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    string data(fs::file_size(path), '\0');
    file.read(data.data(), static_cast<std::streamsize>(data.size()));
    require(file.peek() == EOF, "file changed: " + path.string());
    return data;
}

void write(const fs::path& path, const string& data) {
    require(!fs::is_symlink(path), "unexpected link: " + path.string());
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file << data;
    file.close();
}

Json load(const string& data) {
    using Event = Json::parse_event_t;
    vector<std::set<string>> keys;
    require(data.find('\0') == string::npos, "NUL in certificate JSON");
    try {
        return Json::parse(data, [&](int, Event event, Json& value) {
            if (event == Event::object_start) keys.emplace_back();
            if (event == Event::object_end) keys.pop_back();
            if (event == Event::key)
                require(keys.back().insert(value.get<string>()).second, "duplicate certificate field");
            return true;
        });
    } catch (const Json::exception& e) {
        throw std::runtime_error(string("invalid or nonfinite certificate field: ") + e.what());
    }
}

// Preserve the installed comparison's sorted JSON bytes, including its separators.
static string canonical(const Json& value) {
    if (!value.is_structured()) return value.dump();
    const bool object = value.is_object();
    string out = object ? "{" : "[";
    for (auto it = value.begin(); it != value.end(); ++it) {
        if (it != value.begin()) out += ", ";
        if (object) out += Json(it.key()).dump() + ": ";
        out += canonical(*it);
    }
    return out + (object ? "}" : "]");
}

static Json lines(const string& raw) {
    std::istringstream stream(raw);
    Json list = Json::array();
    for (string line; std::getline(stream, line);) list.push_back(load(line));
    return list;
}

static Json number(double value) {
    if (std::trunc(value) == value && std::abs(value) < 0x1p53)
        return static_cast<int64_t>(value);
    return value;
}

static string decimal(double value) {
    std::ostringstream out;
    out << std::setprecision(17) << value;
    return out.str();
}

static string encode_rows(const Model& model) {
    std::ostringstream out;
    out << "WFROWS1 ";
    for (auto n : model.shape) out << n << ' ';
    out << model.anchors.size() << ' ' << model.rows.size() << '\n';
    for (auto [i, x] : model.anchors) out << i << ' ' << x << '\n';
    for (const auto& row : model.rows) {
        out << row.weight << ' ' << decimal(row.target) << ' ' << row.terms.size();
        for (auto [i, c] : row.terms) out << ' ' << i << ' ' << decimal(c);
        out << '\n';
    }
    return out.str();
}

void check_input_rows(const Model& model, const string& rows) {
    require(encode_rows(model) == rows, "prepared rows differ from proof specification");
}

vector<Fixture> fixtures() {
    const Solver pcg{"WFPCG1", {}}, amg{"WFAMG1", {"--amg"}}, paged{"WFPCG1", {"--spill-rows"}};
    const Solver coarse{"WFSCHWARZ2 1 2", {"--block-size", "1", "--coarse-factor", "2", "--spill-rows"}};
    const Solver blocks{"WFSCHWARZ1 1", {"--block-size", "1", "--workers", "4", "--spill-rows"}};
    Model anchored{{1, 1, 4}, {{0, 2}}, {}};
    for (size_t j = 1; j <= 3; ++j)
        anchored.rows.push_back({1, double(j), {{0, -1}, {j, 1}}});
    Model coupled{{1, 1, 3}, {{0, 1}},
                  {{1, -2, {{1, 1}}}, {3, 2, {{1, 1}}}, {4, -2, {{2, 1}}},
                   {4, 0, {{0, -2}, {1, 1}, {2, 1}}}}};
    Model edges{{1, 1, 3}, {{0, 1}},
                {{1, 0, {{0, -1}, {1, 1}}}, {1, 2, {{0, -1}, {1, 1}}},
                 {2, -2, {{1, -1}, {2, 1}}}}};
    // Independent table for the original gridded CT, gradient and centre operands.
    Model grid{{2, 2, 2}, {}, {}};
    const size_t links[][3] = {{0,4,3}, {0,2,2}, {0,1,1}, {1,5,3}, {1,3,2}, {2,6,3},
                               {2,3,1}, {3,7,3}, {4,6,2}, {4,5,1}, {5,7,2}, {6,7,1}};
    for (auto [i, j, t] : links) grid.rows.push_back({2, double(t), {{i, -1}, {j, 1}}});
    Row centre{64, 1.25, {}};
    for (size_t i = 0; i < 8; ++i) {
        if (i < 7) grid.anchors[i] = 1;
        centre.terms.emplace_back(i, 0.125);
    }
    grid.rows.push_back(centre);
    Field cold(8, 1), warm(8, 1), minimum(8, 1);
    cold.back() = 0;
    warm.back() = 2;
    minimum.back() = 3;
    return {
        {"anchored", anchored, "WFROWS1 1 1 4 1 3\n0 2\n1 1 2 0 -1 1 1\n1 2 2 0 -1 2 1\n1 3 2 0 -1 3 1\n",
         1, {pcg, amg, coarse, blocks}, {{2,0,0,0}, {2,3,4,5}}, {3,4}},
        {"coupled", coupled, "WFROWS1 1 1 3 1 4\n0 1\n1 -2 1 1 1\n3 2 1 1 1\n4 -2 1 2 1\n4 0 3 0 -2 1 1 2 1\n",
         2, {pcg}, {{1,0,0}, {1,1.5,0}, {1,2,-1}}, {0,2}},
        {"edges", edges, "WFROWS1 1 1 3 1 3\n0 1\n1 0 2 0 -1 1 1\n1 2 2 0 -1 1 1\n2 -2 2 1 -1 2 1\n",
         2, {amg, coarse, blocks}, {{1,0,0}, {1,2,0}}, {0,2}},
        {"grid", grid, encode_rows(grid), 4, {paged}, {cold, minimum}, {4,8}},
        {"seeded", grid, encode_rows(grid), 4, {paged}, {warm, minimum}, {4,8}, true}
    };
}

struct Equations {
    Rational energy = 0, squared = 0;
    Vector residual, diagonal;
};

static Rational product(const Row& row, const Vector& x) {
    Rational sum = 0;
    for (auto [i, c] : row.terms) sum += x.at(i) * Rational(c);
    return sum;
}

static Equations equations(const Model& model, const Field& field) {
    const size_t n = model.count();
    require(field.size() == n, "incomplete model support");
    for (auto [i, x] : model.anchors) require(field.at(i) == x, "wrong hard anchor");
    const Vector values(field.begin(), field.end());
    Equations eq{0, 0, Vector(n), Vector(n)};
    for (const auto& row : model.rows) {
        Rational error = Rational(row.target) - product(row, values);
        eq.energy += row.weight * error * error;
        for (auto [i, c] : row.terms) {
            if (model.anchors.contains(i)) continue;
            eq.residual[i] += Rational(c) * row.weight * error;
            eq.diagonal[i] += Rational(c) * row.weight * Rational(c);
        }
    }
    for (const auto& r : eq.residual) eq.squared += r * r;
    return eq;
}

static double exact(const Rational& x) {
    double value = x.convert_to<double>();
    require(std::isfinite(value) && Rational(value) == x, "inexact reference vector");
    return value;
}

std::pair<double, double> metrics(const Model& model, const Field& field) {
    auto eq = equations(model, field);
    return {exact(eq.energy), exact(eq.squared)};
}

Json State::event() const {
    return {{"event", report.at("method") == "multiplicative-schwarz" ? "SweepCommitted" : "IterationCommitted"},
            {"iterations", report.at("iterations")}, {"generation_sha256", generation()},
            {"problem_sha256", report.at("problem_sha256")}};
}

States expected_states(const Fixture& test, const string& tag) {
    const auto& model = test.model;
    const auto& fields = test.fields;
    check_input_rows(model, test.rows);
    const auto n = model.count();
    Field cold(n);
    for (auto [i, x] : model.anchors) cold.at(i) = x;
    require((fields.at(0) != cold) == test.seeded, "wrong initial field");
    double scale = std::sqrt(metrics(model, cold).second);
    if (!scale) scale = 1;
    const auto hash = digest(test.rows);
    Json method;
    if (tag == "WFAMG1") method = {{"method", "amg-pcg"}, {"amg_levels", 1}};
    else if (tag == "WFPCG1") method = {{"method", "jacobi-pcg"}};
    else {
        require(tag == "WFSCHWARZ1 1" || tag == "WFSCHWARZ2 1 2", "unknown solver");
        method = {{"method", "multiplicative-schwarz"}, {"block_size", 1}, {"blocks", n}};
        if (tag == "WFSCHWARZ2 1 2") method["coarse_factor"] = 2;
    }
    States states;
    Rational previous = 0;
    Vector direction(n);
    for (size_t cursor = 0; cursor < fields.size(); ++cursor) {
        const auto& field = fields[cursor];
        const auto eq = equations(model, field);
        const double norm = std::sqrt(exact(eq.squared));
        require((norm == 0) == (cursor + 1 == fields.size()), "unexpected stationarity");
        Vector z(n);
        Rational rz = 0;
        for (size_t i = 0; i < n; ++i) {
            if (eq.diagonal[i] != 0) z[i] = eq.residual[i] / eq.diagonal[i];
            rz += eq.residual[i] * z[i];
        }
        if (tag == "WFAMG1") {
            // Each grounded graph fits one direct coarse solve.
            require(fields.size() == 2, "expected one coarse correction");
            for (size_t i = 0; i < n; ++i)
                direction[i] = Rational(fields[1].at(i)) - Rational(fields[0][i]);
        } else if (tag == "WFPCG1" && cursor) {
            Rational curvature = 0;
            for (const auto& row : model.rows) {
                Rational a = product(row, direction);
                curvature += row.weight * a * a;
            }
            const Rational alpha = previous / curvature;
            for (size_t i = 0; i < n; ++i) {
                require(Rational(fields[cursor - 1][i]) + alpha * direction[i] == Rational(field[i]),
                        "wrong PCG step");
                // The final commit retains the last search direction.
                if (norm) direction[i] = z[i] + (rz / previous) * direction[i];
            }
        } else direction = z;
        previous = rz;
        string raw = tag + " " + hash + " " + to_string(cursor) + "\n";
        Json values = Json::array();
        for (double value : field) {
            raw += decimal(value) + " ";
            values.push_back(number(value));
        }
        raw += '\n';
        for (const Vector* v : {&eq.residual, static_cast<const Vector*>(&direction)}) {
            for (const auto& x : *v) raw += decimal(exact(x)) + " ";
            raw += '\n';
        }
        Json report = {{"backend", "cpu"}, {"precision", "float64"}, {"problem_sha256", hash},
                       {"nodes", n}, {"rows", model.rows.size()}, {"rtol", 1e-12},
                       {"iterations", cursor}, {"residual_norm", number(norm)},
                       {"relative_residual", number(norm / scale)}, {"energy", number(exact(eq.energy))},
                       {"converged", norm == 0}, {"reason", norm ? "maxiter" : "converged"},
                       {"physical_review", "unassessed"}, {"field", values}};
        report.update(method);
        states.push_back({raw, report});
    }
    return states;
}

std::pair<string, Field> decode(const fs::path& folder, const string& tag, const Fixture& test) {
    string pointer = read(folder / "CURRENT");
    require(pointer.size() == 64 && pointer.find_first_not_of("0123456789abcdef") == string::npos,
            "invalid generation");
    auto raw = read(folder / pointer);
    require(digest(raw) == pointer, "checkpoint hash mismatch");
    std::istringstream stream(raw);
    string line;
    require(bool(std::getline(stream, line)) &&
            line == tag + " " + digest(test.rows) + " " + to_string(test.fields.size() - 1),
            "wrong solver, objective or sweep");
    Field field;
    for (int i = 0; i < 3; ++i) {
        require(bool(std::getline(stream, line)), "incomplete checkpoint");
        std::istringstream words(line);
        Field values;
        for (string word; words >> word;) {
            double x = 0;
            auto [end, ec] = std::from_chars(word.data(), word.data() + word.size(), x);
            require(std::isfinite(x), "invalid support");
            require(ec == std::errc{} && end == word.data() + word.size() && word == decimal(x),
                    "noncanonical checkpoint value");
            values.push_back(x);
        }
        require(values.size() == test.model.count(), "invalid support");
        if (i == 0) field = values;
    }
    require(!std::getline(stream, line), "incomplete checkpoint");
    return {pointer, field};
}

void check_journal(const fs::path& folder, std::span<const State> states) {
    std::map<string, string> expected{{"CURRENT", states.back().generation()}};
    for (const auto& state : states) expected.emplace(state.generation(), state.payload);
    require(fs::is_directory(fs::symlink_status(folder)), "unexpected checkpoint journal");
    // A substituted generation also changes CURRENT. Report the inventory error first in either directory order.
    bool matches = true;
    for (const auto& entry : fs::directory_iterator(folder)) {
        auto it = expected.find(entry.path().filename().string());
        require(it != expected.end(), "unexpected checkpoint journal");
        matches &= fs::is_regular_file(entry.symlink_status()) && entry.file_size() == it->second.size() &&
                   read(entry.path()) == it->second;
        expected.erase(it);
    }
    require(expected.empty(), "unexpected checkpoint journal");
    require(matches, "checkpoint state mismatch");
}

void check_result(const Result& result, const Json& report, const Json& events, int status) {
    require(result.status == status, "unexpected native exit " + to_string(result.status) + ": " + result.err);
    // JSON numeric equality alone would silently accept 1.0 in an integer field.
    require(load(result.out).dump() == report.dump(), "native receipt differs from exact reference");
    require(lines(result.err).dump() == events.dump(), "commit notification mismatch");
}

static Result run(vector<string> args, const fs::path& cwd, const fs::path& read_only_sink = {}) {
    Workspace capture;
    auto out = capture.root / "out", err = capture.root / "err";
    vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    const pid_t child = fork();
    require(child >= 0, "fork failed");
    if (child == 0) {
        int stdout_fd = open(out.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
        int stderr_fd = read_only_sink.empty() ? open(err.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600)
                                               : open(read_only_sink.c_str(), O_RDONLY);
        if (dup2(stdout_fd, STDOUT_FILENO) < 0 || dup2(stderr_fd, STDERR_FILENO) < 0 ||
            chdir(cwd.c_str()) != 0) _exit(126);
        close(stdout_fd);
        close(stderr_fd);
        execvp(argv.front(), argv.data());
        _exit(127);
    }
    int status;
    pid_t waited;
    do { waited = waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
    require(waited == child && WIFEXITED(status), args.front() + " did not exit normally");
    require(WEXITSTATUS(status) != 127, "cannot launch " + args.front());
    return {WEXITSTATUS(status), read(out), read_only_sink.empty() ? read(err) : ""};
}

static Json history_entry(const State& state, const Json& report) {
    Json events = Json::array();
    if (state.report.at("iterations") != 0) events.push_back(state.event());
    return {{"generation_sha256", state.generation()}, {"report", report}, {"events", events}};
}

static Json recover(const fs::path& binary, const fs::path& root, const Fixture& test,
                    const Solver& solver, std::span<const State> states) {
    const auto folder = root / solver.tag, problem = root / "input.rows";
    const string last = to_string(states.size() - 1);
    const auto empty = Json::array();
    auto invoke = [&](vector<string> command, bool lost = false) {
        vector<string> args{binary};
        args.insert(args.end(), solver.args.begin(), solver.args.end());
        args.insert(args.end(), command.begin(), command.end());
        return run(args, root, lost ? problem : fs::path{});
    };
    auto initialize = [&](const fs::path& destination) {
        if (test.seeded) return invoke({"seed", problem, destination, root / "initial.wfseed"});
        return invoke({"--events", "solve", problem, destination, "0"});
    };
    auto snapshot = [&](const fs::path& dir, const State& state) {
        auto report = state.report;
        report["generation_sha256"] = state.generation();
        check_result(invoke({"snapshot", problem, dir}), report, empty);
    };
    Json history = Json::array();
    for (size_t i = 0; i < states.size(); ++i) {
        const auto& state = states[i];
        auto prefix = states.first(i + 1);
        vector<string> resume{"--events", "resume-to", problem, folder, to_string(i)};
        auto result = i ? invoke(resume) : initialize(folder);
        check_result(result, state.report, history_entry(state, state.report).at("events"));
        check_journal(folder, prefix);
        snapshot(folder, state);
        check_journal(folder, prefix);
        check_result(invoke({"verify", problem, folder}), state.report, empty,
                     state.report.at("converged").get<bool>() ? 0 : 2);
        check_journal(folder, prefix);
        auto replay = invoke(resume);
        check_result(replay, state.report, empty);
        require(replay.out == result.out, "repeated target changed the report");
        check_journal(folder, prefix);
        history.push_back(history_entry(state, load(result.out)));
    }
    auto rejected = [&](const fs::path& source, size_t cursor, const string& message) {
        auto result = invoke({"--events", "resume-to", source, folder, to_string(cursor)});
        require(result.status == 1 && result.out.empty() && result.err == message + "\n",
                "invalid resume was not rejected");
        check_journal(folder, states);
    };
    auto changed = test.model;
    changed.rows.front().target += 1;
    auto alternate = root / (solver.tag + "-changed.rows");
    write(alternate, encode_rows(changed));
    rejected(alternate, states.size(), "incompatible checkpoint");
    rejected(problem, states.size() - 2, "target precedes committed cursor");

    const string start = test.seeded ? "resume-to" : "solve";
    auto advance = [&](const string& mode, const fs::path& dir, size_t first, size_t target) {
        auto events = Json::array();
        for (size_t i = first; i <= target; ++i) events.push_back(states[i].event());
        check_result(invoke({"--events", mode, problem, dir, to_string(target)}), states[target].report, events);
        check_journal(dir, states.first(target + 1));
    };
    // Fail the event write after each durable commit in a separate journal.
    for (size_t cursor = 1; cursor < states.size(); ++cursor) {
        auto lost = root / (solver.tag + "-lost-" + to_string(cursor));
        if (test.seeded) check_result(initialize(lost), states[0].report, empty);
        if (cursor > 1) advance(start, lost, 1, cursor - 1);
        const auto mode = cursor == 1 ? start : "resume-to";
        auto failure = invoke({"--events", mode, problem, lost, last}, true);
        require(failure.status == 1 && failure.out.empty(), "event sink failure ignored");
        check_journal(lost, states.first(cursor + 1));
        snapshot(lost, states[cursor]);
        check_journal(lost, states.first(cursor + 1));
        advance("resume-to", lost, cursor + 1, states.size() - 1);
    }
    for (const auto& mode : {start, string("resume")}) {
        auto other = root / (solver.tag + "-" + mode);
        if (mode != "solve") {
            check_result(initialize(other), states[0].report, empty);
            check_journal(other, states.first(1));
        }
        if (mode == "resume") write(other / ".stage", "incomplete transaction");
        advance(mode, other, 1, states.size() - 1);
    }
    require(read(problem) == test.rows, "prepared input changed");
    return history;
}

static Json source(const string& path, const string& contents) {
    return {{"path", path}, {"sha256", digest(contents)}};
}

Json proof_sources(const string& rows, const References& references) {
    auto sources = Json::array({source("input.rows", rows)});
    Json reports;
    for (const auto& [tag, states] : references) {
        for (const auto& state : states) {
            reports[tag].push_back(history_entry(state, state.report));
            sources.push_back(source(tag + "/" + state.generation(), state.payload));
        }
        sources.push_back(source(tag + "/CURRENT", states.back().generation()));
    }
    sources.push_back(source("native.json", canonical(reports)));
    return sources;
}

static Json operands(const Json& grid) {
    return Json::array({grid.at("target"), grid.at("weights"), grid.at("ct").at("volume")});
}

void check_sources(const fs::path& root, const Json& objective) {
    auto sources = objective.at("sources");
    if (objective.contains("grid"))
        for (const auto& item : operands(objective.at("grid"))) sources.push_back(item);
    for (const auto& entry : sources) {
        const auto name = entry.at("path").get<string>();
        auto path = root / name;
        require(!fs::is_symlink(path.parent_path()) && fs::is_regular_file(fs::symlink_status(path)) &&
                digest(read(path)) == entry.at("sha256").get<string>(), "pinned proof source changed: " + name);
    }
}

template<class T>
static string little(const vector<T>& values) {
    string data;
    for (T x : values) {
        auto bytes = std::bit_cast<std::array<char, sizeof(T)>>(x);
        if constexpr (std::endian::native == std::endian::big) std::reverse(bytes.begin(), bytes.end());
        data.append(bytes.data(), bytes.size());
    }
    return data;
}

template<class T>
static string npy(const string& dtype, const vector<size_t>& shape, const vector<T>& values) {
    static_assert(sizeof(float) == 4 && sizeof(double) == 8);
    string header = "{'descr': '<" + dtype + "', 'fortran_order': False, 'shape': (";
    size_t count = 1;
    for (auto n : shape) {
        if (header.back() != '(') header += ", ";
        header += to_string(n);
        count *= n;
    }
    require(values.size() == count, "wrong NPY support");
    header += "), }";
    require(header.size() <= 117, "oversized fixture NPY header");
    header.resize(117, ' ');
    return "\x93NUMPY\x01" + string("\0\x76\0", 3) + header + "\n" + little(values);
}

static Json objective_for(const fs::path& root, const Fixture& test) {
    const auto& model = test.model;
    Json objective = {{"shape_zyx", model.shape}};
    if (test.name != "grid" && test.name != "seeded") {
        for (auto [i, value] : model.anchors) objective["anchors"].push_back({i, value});
        for (const auto& row : model.rows) {
            Json terms = Json::array();
            for (auto [i, c] : row.terms) terms.push_back({i, number(c)});
            objective["observations"].push_back({{"terms", terms}, {"weight", row.weight},
                                                  {"target", number(row.target)}});
        }
        return objective;
    }
    auto operand = [&](const string& name, const string& raw) {
        write(root / name, raw);
        return source(name, raw);
    };
    vector<uint16_t> ct(27, 5);
    for (int i : {0, 2, 6, 8, 18, 20, 24}) ct[i] = 0;
    Json origin = {10, 20, 30};
    objective["grid"] = {
        {"origin_xyz", origin}, {"spacing_xyz", {2, 4, 6}},
        {"target", operand("target.npy", npy("f4", {2,2,2,3}, vector<float>(24, 0.5f)))},
        {"weights", operand("weights.npy", npy("f8", {2,2,2}, Field{1,3,3,1,3,1,1,3}))},
        {"fibres", Json::array({{{"to_xyz", {11,22,33}}, {"target", "5/4"}, {"weight", 64}}})},
        {"ct", {{"origin_xyz", origin}, {"spacing_xyz", {1,2,3}},
                {"volume", operand("ct.npy", npy("u2", {3,3,3}, ct))}, {"black", 0},
                {"exterior_faces", {"x_min", "x_max"}}, {"anchor", 1}}}
    };
    return objective;
}

Json prepare_witness(const fs::path& binary, const fs::path& root, const Fixture& test) {
    require(fs::create_directory(root), "witness workspace already exists");
    write(root / "input.rows", test.rows);
    auto objective = objective_for(root, test);
    References references;
    for (const auto& solver : test.solvers)
        references.emplace_back(solver.tag, expected_states(test, solver.tag));
    objective["sources"] = proof_sources(test.rows, references);
    Json witness = {{"input_sha256", digest(test.rows)}};
    if (objective.contains("grid")) witness["grid"] = objective.at("grid");
    if (test.seeded) {
        auto raw = "WFSEED1 " + digest(test.rows) + "\n" + little(test.fields.front());
        write(root / "initial.wfseed", raw);
        objective["sources"].push_back(source("initial.wfseed", raw));
        witness["seed_sha256"] = digest(raw);
    }
    auto spec = canonical(objective);
    auto request = "{\"version\": 1, \"property\": \"exact_minimum\", \"spec_sha256\": \"" + digest(spec) + "\"}";
    write(root / "spec.json", spec);
    write(root / "request.json", request);
    witness["spec_sha256"] = digest(spec);
    witness["request_sha256"] = digest(request);
    for (size_t i = 0; i < test.solvers.size(); ++i) {
        const auto& solver = test.solvers[i];
        witness["recovery"][solver.tag] = recover(binary, root, test, solver, references[i].second);
    }
    write(root / "native.json", canonical(witness.at("recovery")));
    check_sources(root, objective);
    require(read(root / "spec.json") == spec && read(root / "request.json") == request, "witness inputs changed");
    return witness;
}

void check_model(const string& raw, const Model& model, const Field& field) {
    require(field.size() == model.count(), "incomplete model support");
    int scale = 1;
    auto include = [&](double x) {
        scale = std::lcm(scale, denominator(Rational(x)).convert_to<int>());
    };
    for (const auto& row : model.rows) {
        include(row.target);
        for (auto [i, c] : row.terms) include(c);
    }
    // A continuation on any subsequent line can change a Lean declaration.
    // Match the entire FieldModel.lean emitted by the pinned historical generator.
    std::ostringstream expected;
    expected << "import WindingPilot.Owned\nimport WindingPilot.FieldValues\n"
                "open WindingPilot.Optimality WindingPilot.Owned\nnamespace CertifiedField\n"
                "set_option maxRecDepth 100000\nset_option maxHeartbeats 0\n"
                "def nodeCount : Nat := " << field.size() << "\ndef rows : List SparseRow := [";
    for (const auto& row : model.rows) {
        if (&row != &model.rows.front()) expected << ", ";
        expected << "⟨" << row.weight << ", [";
        for (size_t j = 0; j < row.terms.size(); ++j) {
            auto [i, c] = row.terms[j];
            if (j) expected << ", ";
            expected << '(' << i << ", " << Rational(c) * scale << ')';
        }
        expected << "], " << Rational(row.target) * scale << "⟩";
    }
    expected << "]\ndef values : FieldValues := (.leaf [";
    for (size_t i = 0; i < field.size(); ++i) {
        require(std::trunc(field[i]) == field[i], "expected integral final witness");
        if (i) expected << ", ";
        expected << "(" << Rational(field[i]) << ", ";
        if (model.anchors.contains(i)) expected << "some (" << model.anchors.at(i) << ")";
        else expected << "none";
        expected << ")";
    }
    expected << "])\ntheorem valueCount : values.checkedSize = some nodeCount := by decide\n"
                "theorem lookup_flat : values.flatten.length = nodeCount ∧ "
                "∀ i, values.entry i = values.flatten[i]?.getD (0, none) :=\n"
                "  fieldValues_lookup values nodeCount valueCount\n"
                "def free (i : Nat) := (values.entry i).2.isNone\n"
                "def anchors : QField := ⟨fun i => (values.entry i).2.getD 0, 1, by decide⟩\n"
                "def x : QField := ⟨fun i => (values.entry i).1, 1, by decide⟩\n"
                "theorem closed : (rows.all fun r => r.terms.all fun t => decide (t.1 < nodeCount)) = true"
                " := by decide\nend CertifiedField\n";
    require(raw == expected.str(), "Lean model differs from prepared observations or decoded witness");
}

// These tiny historical bundles use single-disk ZIP32, stored or raw DEFLATE.
// Read member bytes in memory; never extract names supplied by the archive.
static std::map<string, string> archive(const fs::path& path) {
    constexpr size_t limit = 1 << 20;
    require(fs::file_size(path) <= limit, "oversized certificate archive");
    const string zip = read(path);
    auto word = [&](size_t pos, size_t bytes = 2) {
        size_t value = 0;
        for (size_t i = 0; i < bytes; ++i)
            value |= size_t(static_cast<unsigned char>(zip.at(pos + i))) << (8 * i);
        return value;
    };
    require(zip.size() >= 22, "short certificate archive");
    const size_t end = zip.size() - 22;
    const size_t count = word(end + 10), directory = word(end + 16, 4);
    require(word(end, 4) == 0x06054b50 && word(end + 4, 4) == 0 && word(end + 20) == 0 &&
            word(end + 8) == count && directory + word(end + 12, 4) == end,
            "invalid certificate directory");
    std::map<string, string> files;
    size_t entry = directory, local = 0, total = 0;
    for (size_t i = 0; i < count; ++i) {
        require(entry + 46 <= end && word(entry, 4) == 0x02014b50 && word(entry + 34) == 0 &&
                word(entry + 42, 4) == local && word(local, 4) == 0x04034b50 &&
                zip.compare(entry + 8, 22, zip, local + 6, 22) == 0 && word(entry + 8) == 0,
                "inconsistent certificate headers");
        const auto method = word(entry + 10), crc = word(entry + 16, 4);
        const auto packed = word(entry + 20, 4), size = word(entry + 24, 4), length = word(entry + 28);
        const auto name = zip.substr(entry + 46, length);
        require(name.size() == length && zip.compare(local + 30, length, name) == 0,
                "inconsistent certificate member");
        local += 30 + length + word(local + 28);
        entry += 46 + length + word(entry + 30) + word(entry + 32);
        total += size;
        require(entry <= end && local + packed <= directory && total <= limit, "invalid certificate sizes");
        string data;
        if (method == 0) {
            require(packed == size, "invalid stored certificate member");
            data = zip.substr(local, size);
        } else {
            require(method == 8, "unsupported certificate compression");
            data.resize(size + 1);
            z_stream stream{};
            stream.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(zip.data() + local));
            stream.avail_in = static_cast<uInt>(packed);
            stream.next_out = reinterpret_cast<Bytef*>(data.data());
            stream.avail_out = static_cast<uInt>(data.size());
            require(inflateInit2(&stream, -MAX_WBITS) == Z_OK, "cannot initialize DEFLATE");
            const int status = inflate(&stream, Z_FINISH);
            inflateEnd(&stream);
            require(status == Z_STREAM_END && stream.total_out == size && stream.total_in == packed,
                    "invalid compressed certificate member");
            data.resize(size);
        }
        require(crc32_z(0, reinterpret_cast<const Bytef*>(data.data()), size) == crc,
                "certificate CRC mismatch");
        require(files.emplace(name, std::move(data)).second, "duplicate certificate member");
        local += packed;
    }
    require(entry == end && local == directory, "incomplete certificate archive");
    return files;
}

void check_bundle(const fs::path& path, const Json& receipt, size_t count, size_t block,
                  const Model* model, const Field& field) {
    const auto files = archive(path);
    require(load(files.at("receipt.json")).dump() == receipt.dump(), "published receipt mismatch");
    const std::map<string, string> members{
        {"field.npy", "field"}, {"request.json", "request"}, {"problem.json", "spec"},
        {"FieldModel.lean", "model"}, {"GlobalMinimum.lean", "composition"}, {"owners.jsonl", "proof"}};
    for (const auto& [name, key] : members)
        require(digest(files.at(name)) == receipt.at(key + "_sha256").get<string>(), "published " + name + " mismatch");
    if (model) check_model(files.at("FieldModel.lean"), *model, field);
    const auto owners = lines(files.at("owners.jsonl"));
    require(block && owners.size() == (count + block - 1) / block &&
            receipt.at("owner_count").dump() == to_string(owners.size()) &&
            receipt.at("block_nodes").dump() == to_string(block), "incomplete owners");
    require(files.size() == members.size() + owners.size() + 1, "unlisted or missing owner proof");
    for (size_t lo = 0; lo < count; lo += block) {
        std::ostringstream proof;
        proof << "owners/Owner" << std::setw(16) << std::setfill('0') << lo << ".lean";
        require(files.contains(proof.str()), "unlisted or missing owner proof");
        Json owner = {{"lo", lo}, {"hi", std::min(lo + block, count)}, {"proof", proof.str()},
                      {"sha256", digest(files.at(proof.str()))}};
        require(owners.at(lo / block).dump() == owner.dump(), "wrong owner partition or proof");
    }
}

struct HistoricalVerifier {
    fs::path interpreter, script;

    HistoricalVerifier(const fs::path& env, const fs::path& workspace)
        : interpreter(env / "bin/python"), script(workspace / "verification/scripts/certify_field.py") {
        require(fs::is_regular_file(env / "pyvenv.cfg") && fs::is_regular_file(interpreter),
                "use the installed core verifier in a virtual environment");
        fs::path package;
        for (const auto& dir : fs::directory_iterator(env / "lib")) {
            auto site = dir.path() / "site-packages";
            if (!fs::is_regular_file(site / "field_certification.py")) continue;
            require(package.empty() && fs::canonical(site).parent_path().parent_path() == env / "lib" &&
                    !fs::is_symlink(site / "field_certification.py"), "ambiguous or external core verifier");
            package = site / "winding_field_verification";
        }
        require(!package.empty() && fs::is_directory(fs::symlink_status(package)),
                "missing installed core verifier");
        const auto project = workspace / "verification";
        fs::create_directory(project);
        for (fs::recursive_directory_iterator it(package); it != fs::recursive_directory_iterator(); ++it) {
            auto name = it->path().filename();
            if (name == ".lake" || name == "__pycache__") {
                it.disable_recursion_pending();
                continue;
            }
            require(!it->is_symlink(), "external verifier source");
            auto target = project / it->path().lexically_relative(package);
            if (it->is_directory()) fs::create_directory(target);
            else fs::copy_file(it->path(), target);
        }
        require(fs::is_regular_file(script), "missing installed certificate script");
        auto build = run({"lake", "--wfail", "build", "WindingPilot"}, project);
        require(build.status == 0, "Lean verifier build failed: " + build.out + build.err);
    }

    Result operator()(const fs::path& root, const fs::path& bundle, const string& request_hash,
                      size_t block, const string& spec = "spec.json") const {
        return run({interpreter, "-E", "-s", script, root / spec, root / "field.npy", "--request",
                    root / "request.json", "--request-sha256", request_hash, "--block-nodes",
                    to_string(block), "--publish", bundle}, root);
    }
};

static Json check_inputs(const HistoricalVerifier& verify, const fs::path& root, const fs::path& bundle,
                         const Fixture& test, const string& request_hash, const string& field) {
    Json rejected = {{"wrong_objective", "problem digest differs from the independent request"},
                     {"stale_request", "verification request digest differs"},
                     {"incomplete_support", "owner proofs require the complete declared ZYX volume"}};
    auto reject = [&](const string& diagnostic, bool stale = false, const string& spec = "spec.json") {
        auto result = verify(root, bundle, stale ? string(64, '0') : request_hash, test.block, spec);
        require(result.status == 1 && result.out.empty() &&
                result.err.ends_with("ValueError: " + diagnostic + "\n"), "expected rejection for " + diagnostic);
        require(!fs::exists(fs::symlink_status(bundle)), "invalid proof was published");
    };
    auto model = load(read(root / "spec.json"));
    model["anchors"] = Json::array({{0, 3}});
    write(root / "other.json", canonical(model));
    reject(rejected.at("wrong_objective"), false, "other.json");
    reject(rejected.at("stale_request"), true);
    const auto [z, y, x] = test.model.shape;
    Field partial;
    for (size_t i = 0; i < test.model.count(); ++i)
        if ((i + 1) % x) partial.push_back(test.fields.back()[i]);
    write(root / "field.npy", npy("f8", {z,y,x-1}, partial));
    reject(rejected.at("incomplete_support"));
    write(root / "field.npy", field);
    auto& changes = rejected["changed_operands"];
    for (const string name : {"input.rows", "native.json", "initial.wfseed"})
        if (name != "initial.wfseed" || test.seeded) changes[name] = "evidence hash mismatch: " + name;
    if (model.contains("grid")) {
        for (const auto& item : operands(model.at("grid"))) {
            auto name = item.at("path").get<string>();
            changes[name] = "grid operand digest differs: " + name;
        }
    }
    for (const auto& [name, diagnostic] : changes.items()) {
        auto path = root / name;
        auto original = read(path);
        write(path, original + '\0');
        reject(diagnostic);
        write(path, original);
    }
    return rejected;
}

static Json check_fixture(const fs::path& binary, const fs::path& root,
                          const HistoricalVerifier& verify, const Fixture& test) {
    auto witness = prepare_witness(binary, root, test);
    const auto request = witness.at("request_sha256").get<string>();
    const auto [z, y, x] = test.model.shape;
    for (const auto& solver : test.solvers) {
        const auto& tag = solver.tag;
        auto folder = root / tag;
        auto [generation, field] = decode(folder, tag, test);
        Json hashes = Json::array();
        for (const auto& entry : witness.at("recovery").at(tag))
            hashes.push_back(entry.at("generation_sha256"));
        require(generation == hashes.back().get<string>() && field == test.fields.back(), "recovered checkpoint changed");
        for (bool tamper : {false, true}) {
            if (tamper) field.back() += 1;
            auto raw = npy("f8", {z,y,x}, field);
            write(root / "field.npy", raw);
            auto bundle = root / (tag + (tamper ? "-tamper.zip" : "-verified.zip"));
            if (!witness.contains("rejected_inputs"))
                witness["rejected_inputs"] = check_inputs(verify, root, bundle, test, request, raw);
            auto result = verify(root, bundle, request, test.block);
            require(!result.out.empty(), result.err);
            auto receipt = load(result.out);
            require(result.status == int(tamper), "unexpected verifier exit");
            require(receipt.at("certified").is_boolean() && receipt.at("certified") == !tamper &&
                    receipt.at("verdict") == (tamper ? "inconclusive" : "certified") &&
                    receipt.at("energy_budget").is_null() && receipt.at("field_budget_raw").is_null(),
                    "wrong proof verdict");
            require(receipt.at("property") == "exact_minimum", "wrong property");
            require(receipt.at("spec_sha256") == witness.at("spec_sha256") &&
                    receipt.at("request_sha256").get<string>() == request, "objective or request mismatch");
            require(receipt.at("field_sha256").get<string>() == digest(raw), "decoded field mismatch");
            if (tamper) {
                require(!fs::exists(fs::symlink_status(bundle)), "perturbed field published");
                auto diagnostic = receipt.at("kernel_diagnostic").get<string>();
                require(receipt.at("failed_owner").dump() == Json(test.failed_owner).dump() &&
                        diagnostic.find("checkOwner") != string::npos && diagnostic.find("is false") != string::npos,
                        "missing owner counterexample");
            } else check_bundle(bundle, receipt, field.size(), test.block, &test.model, field);
            witness["cases"].push_back({{"solver", tag}, {"generations", hashes},
                                        {"checkpoint_sha256", generation}, {"tampered", tamper},
                                        {"receipt", receipt}});
        }
        check_journal(folder, expected_states(test, tag));
    }
    auto spec = read(root / "spec.json");
    require(digest(spec) == witness.at("spec_sha256").get<string>() && digest(read(root / "request.json")) == request,
            "witness inputs changed");
    check_sources(root, load(spec));
    return witness;
}

Json check(const fs::path& binary, const fs::path& env) {
    Workspace workspace;
    const auto hash = digest(read(binary));
    HistoricalVerifier verify(env, workspace.root);
    Json summary;
    const std::map<string, string> keys{{"coupled", "coupled_recovery"}, {"edges", "edge_recovery"},
                                        {"grid", "grid_recovery"}, {"seeded", "seed_recovery"}};
    size_t cases = 0;
    for (const auto& test : fixtures()) {
        auto witness = check_fixture(binary, workspace.root / test.name, verify, test);
        cases += witness.at("cases").size();
        if (test.name == "anchored") summary = witness;
        else summary[keys.at(test.name)] = witness;
    }
    require(cases == 20, "incomplete witness campaign");
    const auto& cold = summary.at("grid_recovery").at("recovery").at("WFPCG1").back();
    const auto& warm = summary.at("seed_recovery").at("recovery").at("WFPCG1").back();
    require(cold.at("report").dump() == warm.at("report").dump() &&
            cold.at("generation_sha256") != warm.at("generation_sha256"),
            "seed must preserve the solution while retaining its own PCG direction");
    require(digest(read(binary)) == hash, "native executable changed");
    summary["binary_sha256"] = hash;
    summary["status"] = "PASS";
    return summary;
}
} // namespace certificate
