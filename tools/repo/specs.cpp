#include "specs.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <openssl/evp.h>
#include <unicode/locid.h>
#include <unicode/regex.h>
#include <unicode/utf8.h>

namespace specs {
using std::string;
using std::to_string;

void require(bool ok, const string& message) {
    if (!ok) throw std::runtime_error(message);
}

string digest(const string& data) {
    unsigned char bytes[32];
    require(EVP_Digest(data.data(), data.size(), bytes, nullptr, EVP_sha256(), nullptr) == 1,
            "SHA-256 failed");
    string sha;
    constexpr char hex[] = "0123456789abcdef";
    for (auto byte : bytes) {
        sha += hex[byte >> 4];
        sha += hex[byte & 15];
    }
    return sha;
}

Json decode(const string& raw) {
    require(!raw.starts_with("\xef\xbb\xbf") && raw.find('\0') == string::npos, "invalid JSON");
    std::vector<Paths> keys;
    return Json::parse(raw, [&](int depth, Json::parse_event_t event, Json& data) {
        using Event = Json::parse_event_t;
        require(depth <= 512, "excessive JSON nesting");
        if (event == Event::object_start) keys.emplace_back();
        if (event == Event::key) {
            const auto& key = data.get_ref<const string&>();
            require(keys.back().insert(key).second, "duplicate key '" + key + "'");
        }
        if (event == Event::object_end) keys.pop_back();
        if (event == Event::value) require(!data.is_number_float(), "invalid number");
        return true;
    });
}

namespace {
const string rid_pattern = R"([A-Z][A-Z0-9]*-(?:(?!000)[0-9]{3}|[1-9][0-9]{3,}))";
const string cid_pattern = "C-" + rid_pattern;
const string modal = R"(\b(?:MUST NOT|SHOULD NOT|MUST|SHOULD|MAY)\b)";
const string code = "`[^`]+`";
const string trigger = R"(\b(?:WHERE|WHILE|WHEN|BEFORE|AFTER|IF|THEN)\b)";
const string placeholder =
    R"((?i)\b(?:tbd|todo|fixme|placeholder|tbc|xxx|lorem ipsum)\b|^(?:n/?a|none|null|unknown|pending|pass|fail|ok|example|test|true|false|works|as expected|valid|success|see above|see test|skipped|not[ _-]?(?:run|executed|tested)|no tests (?:ran|run)|0 tests|blocked|pass(?:ed)?|failed|unavailable|unsupported)[. ]*$|^[^\p{L}\p{N}_]*$)";
const string vague =
    R"((?i)\b(?:as appropriate|whenever possible|if necessary|try to|make sure|properly|correctly|)"
    R"(efficiently|quickly|reasonable|robust|scalable|optimized|best practices|user-friendly|)"
    R"(high performance|sufficient|adequate|seamless|production-ready|etc)\b)";
const Strings columns = {"ID", "Source", "Statement", "Acceptance", "Method", "Check"};
const Strings fields = {"Scope", "Inputs", "Preconditions", "Postconditions", "Invariants",
                        "Failures", "Effects", "Implementation"};
const Paths methods = {"INSPECTION", "ANALYSIS", "DEMONSTRATION", "TEST"};

bool excluded(const string& path) {
    static const Paths admin = {"docs/migration/STATUS.md", "records/state.json", "docs/spec-audit.md"};
    return admin.contains(path) || path.starts_with("records/spec-reports/");
}

void utf8(const string& s) {
    require(s.size() <= INT32_MAX, "oversized text");
    for (int32_t i = 0, n = static_cast<int32_t>(s.size()); i < n;) {
        UChar32 c;
        U8_NEXT(s.data(), i, n, c);
        require(c >= 0, "invalid UTF-8");
    }
}

string bytes(const icu::UnicodeString& s) {
    string out;
    return s.toUTF8String(out);
}

void checked(UErrorCode status) {
    require(U_SUCCESS(status), u_errorName(status));
}

const icu::RegexPattern& pattern(const string& expression) {
    static std::map<string, std::unique_ptr<icu::RegexPattern>> cache;
    auto& compiled = cache[expression];
    if (!compiled) {
        // The controlled grammar treats only letters, numbers and '_' as word characters.
        string re = expression;
        const string boundary = R"((?:(?<![\p{L}\p{N}_])(?=[\p{L}\p{N}_])|(?<=[\p{L}\p{N}_])(?![\p{L}\p{N}_])))";
        for (size_t pos = 0; (pos = re.find("\\b", pos)) != string::npos; pos += boundary.size())
            re.replace(pos, 2, boundary);
        UErrorCode status = U_ZERO_ERROR;
        compiled.reset(icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(re), 0, status));
        checked(status);
    }
    return *compiled;
}

struct Match {
    size_t start, end;
    Strings groups;
    const string& operator[](size_t i) const { return groups.at(i); }
};

std::vector<Match> matches(const string& s, const string& expression, bool first = false) {
    auto text = icu::UnicodeString::fromUTF8(s);
    auto input = text;
    // Match English keywords with simple case folding. Full folding turns ß into "ss".
    const bool insensitive = expression.starts_with("(?i)");
    if (insensitive) {
        for (int32_t i = 0; i < input.length(); ++i) {
            const auto c = input.charAt(i);
            const auto lower = c == 0x130 || c == 0x131 ? 'i' : u_foldCase(c, U_FOLD_CASE_DEFAULT);
            if (lower != c) input.setCharAt(i, lower);
        }
    }
    UErrorCode status = U_ZERO_ERROR;
    const auto re = insensitive ? expression.substr(4) : expression;
    std::unique_ptr<icu::RegexMatcher> matcher(pattern(re).matcher(input, status));
    checked(status);
    std::vector<Match> out;
    int32_t last = 0;
    size_t offset = 0;
    while (matcher->find(status)) {
        const auto start = matcher->start(status);
        offset += bytes(text.tempSubStringBetween(last, start)).size();
        Strings groups;
        for (int i = 0; i <= matcher->groupCount(); ++i) {
            const auto begin = matcher->start(i, status);
            groups.push_back(begin < 0 ? "" : bytes(text.tempSubStringBetween(begin, matcher->end(i, status))));
        }
        last = matcher->end(status);
        const auto end = offset + groups[0].size();
        out.push_back({offset, end, std::move(groups)});
        offset = end;
        if (first) break;
    }
    checked(status);
    return out;
}

bool has(const string& s, const string& re) { return !matches(s, re, true).empty(); }
bool full(const string& s, const string& re) { return has(s, "\\A(?:" + re + ")\\z"); }
bool sha(const Json& s) { return s.is_string() && full(s.get<string>(), "[0-9a-f]{64}"); }

string replace(const string& s, const string& re, const string& replacement) {
    auto text = icu::UnicodeString::fromUTF8(s);
    UErrorCode status = U_ZERO_ERROR;
    std::unique_ptr<icu::RegexMatcher> matcher(pattern(re).matcher(text, status));
    checked(status);
    auto out = matcher->replaceAll(icu::UnicodeString::fromUTF8(replacement), status);
    checked(status);
    return bytes(out);
}

Strings split(const string& s, const string& delimiter) {
    Strings out;
    size_t start = 0;
    for (size_t pos; (pos = s.find(delimiter, start)) != string::npos; start = pos + delimiter.size())
        out.push_back(s.substr(start, pos - start));
    out.push_back(s.substr(start));
    return out;
}

Strings lines(const string& s) {
    utf8(s);
    return split(replace(s, R"(\r\n|[\r\v\f\x1c-\x1e\x85\x{2028}\x{2029}])", "\n"), "\n");
}

string strip(const string& s) { return replace(s, R"(^[\s\x1c-\x1f]+|[\s\x1c-\x1f]+$)", ""); }
string strip(const string& s, const string& chars) {
    auto start = s.find_first_not_of(chars);
    return start == string::npos ? "" : s.substr(start, s.find_last_not_of(chars) - start + 1);
}

string plain(const string& s) { return replace(s, R"(`[^`]*`|\]\([^)]+\))", " "); }
string masked(string s) {
    for (const auto& hit : matches(s, code)) s.replace(hit.start, hit.end - hit.start, hit[0].size(), 'z');
    return s;
}

void exact(const Json& obj, const string& names) {
    const auto keys = split(names, " ");
    require(obj.is_object() && obj.size() == keys.size() &&
                std::ranges::all_of(keys, [&](const auto& key) { return obj.contains(key); }),
            "expected exactly " + names);
}

void value(const string& s, const string& label) {
    // Python 3.12 uses Unicode 15.0 for str.isprintable().
    require(s == strip(s) && !has(s, R"([^\p{Age=15.0}]|(?! )[\p{C}\p{Z}])") && has(s, R"([\p{L}\p{N}])") &&
                !has(strip(s, "`*_~[](){}!?.,:; \"'"), placeholder),
            label + ": empty or placeholder value");
}

Strings cells(const string& line) {
    require(line.starts_with('|') && line.ends_with('|'), "expected a Markdown table row");
    auto parts = split(line.substr(1, line.size() - 2), "|");
    require(parts.size() == columns.size(), "wrong number of table columns");
    for (auto& cell : parts) cell = strip(cell);
    return parts;
}

void advice(Strings& warnings, const string& rid, const string& text, size_t limit) {
    for (auto& part : split(replace(text, R"((?<=[.!?])\s+)", "\n"), "\n")) {
        auto prose = plain(part);
        if (matches(prose, R"(\S+)").size() > limit)
            warnings.push_back(rid + ": review sentence length (target " + to_string(limit) + ")");
        auto hits = matches(prose, vague, true);
        if (!hits.empty())
            warnings.push_back(rid + ": check observable meaning of '" + hits.front()[0] + "'");
    }
}

Strings action_key(const string& s) {
    auto fold = [](const string& part) {
        return replace(strip(bytes(icu::UnicodeString::fromUTF8(part).foldCase())), R"(\s+)", " ");
    };
    Strings parts;
    size_t i = 0;
    for (const auto& hit : matches(s, code)) {
        parts.push_back(fold(s.substr(i, hit.start - i)));
        parts.push_back(hit[0]);
        i = hit.end;
    }
    parts.push_back(fold(s.substr(i)));
    return parts;
}
} // namespace

string grammar(const string& statement) {
    const auto text = masked(statement);
    auto keywords = matches(text, modal);
    require(keywords.size() == 1 &&
                !has(text, R"(\b(?:SHALL|REQUIRED|RECOMMENDED|OPTIONAL|MIGHT|CAN|MUSTN'T)\b)"),
            "expected one supported uppercase modality");
    const auto& keyword = keywords.front();
    const auto before = text.substr(0, keyword.start), after = text.substr(keyword.end);
    require(before.ends_with(' ') && after.starts_with(' ') && after.ends_with('.'),
            "malformed response or missing final period");
    require(!has(after, R"((?i)^ (?:not|must|should|may|shall)\b)"), "invalid or repeated modality");
    const string repeated = R"((?i)\b(?:should|must|shall|may)\b)";
    require(!has(after, repeated), "extra modality in response");
    require(matches(before, R"(\b(?:WHEN|BEFORE|AFTER)\b)").size() <= 1, "multiple triggering events");
    const auto prefix = matches(before, R"(^(?:(.+), (THEN )?the |The )(.+) $)");
    require(!prefix.empty(), "invalid condition or actor");
    const auto& condition = prefix.front()[1];
    if (!condition.empty()) {
        auto triggers = matches(condition, trigger);
        require(!triggers.empty() && triggers.front().start == 0, "invalid trigger");
        string tokens;
        for (size_t i = 0; i < triggers.size(); ++i) {
            const auto& hit = triggers[i];
            const bool last = i + 1 == triggers.size();
            const auto end = last ? condition.size() : triggers[i + 1].start;
            const auto part = condition.substr(hit.end, end - hit.end);
            value(strip(part, " ,"), "trigger");
            require(last || part.ends_with(", "), "invalid trigger");
            tokens += hit[0] + " ";
        }
        require(!prefix.front()[2].empty()
                    ? tokens == "IF "
                    : full(tokens, "(?:WHERE )?(?:WHILE )?(?:(?:WHEN|BEFORE|AFTER) )?"),
                "invalid trigger sequence");
    }
    const auto& actor = prefix.front()[3];
    require(!has(plain(actor), trigger), "unexpected trigger");
    value(actor, "actor");
    if (after != " fail." && after != " pass.") value(after.substr(1), "response");
    require(!has(plain(actor), repeated), "invalid actor modality");
    return keyword[0];
}

string Matrix::reference(const string& cell) const {
    auto name = cell.size() > 2 ? cell.substr(1, cell.size() - 2) : "";
    require(full(cell, "`[^`]+`") && paths.contains(name), "missing tracked reference " + cell);
    require(!excluded(name) && name != "records/status-history.md" && name != "records/path-moves.csv",
            "volatile reference " + cell);
    return name;
}

void Matrix::row(const string& cid, const Strings& parts) {
    const auto& rid = parts[0];
    const auto& statement = parts[2];
    const auto& acceptance = parts[3];
    require(full(rid, rid_pattern) && cid.starts_with("C-" + rid.substr(0, rid.find('-') + 1)),
            "invalid ID '" + rid + "' for " + cid);
    require(!requirements.contains(rid), "duplicate requirement " + rid);
    require(methods.contains(parts[4]), rid + ": invalid method");
    value(statement, "statement");
    value(acceptance, "acceptance");
    require(!has(masked(acceptance), modal), rid + ": obligation in acceptance");
    const auto modality = grammar(statement);
    advice(warnings, rid, statement, 20);
    advice(warnings, rid, acceptance, 25);
    auto keyword = matches(masked(statement), modal).front();
    const auto response = statement.substr(keyword.end);
    if (has(plain(response), R"((?i)\b(?:and|or|then)\b|;|\.\s+[a-z])"))
        warnings.push_back(rid + ": check for independent responses");
    auto key = action_key(statement.substr(0, keyword.start) + response);
    if (auto it = actions.find(key); it != actions.end()) {
        auto& [other, previous] = it->second;
        require(previous.ends_with(" NOT") == modality.ends_with(" NOT"), rid + " contradicts " + other);
        warnings.push_back(rid + ": review overlap with " + other);
    }
    actions[key] = {rid, modality};
    requirements[rid] = {{"contract", cid}, {"source", reference(parts[1])}, {"statement", statement},
                         {"acceptance", acceptance}, {"method", parts[4]}, {"check", reference(parts[5])},
                         {"modality", modality}};
}

void Matrix::parse(const string& path, const string& text) {
    auto raw = lines(text);
    documents.insert(path);
    std::vector<std::pair<size_t, string>> input;
    for (size_t i = 0; i < raw.size(); ++i) {
        require(!has(raw[i], R"(^(?:    |\t| {0,3}(?:```|~~~|<))|<!--)"),
                path + ": hidden or indented specification");
        auto line = strip(raw[i]);
        if (!line.empty()) input.emplace_back(i + 1, line);
    }
    const auto pos = text.find(declaration);
    require(!input.empty() && input.front().second.starts_with("# ") && pos != string::npos &&
                text.find(declaration, pos + 1) == string::npos,
            path + ": title or BCP 14 declaration missing");
    size_t i = 0;
    bool declared = false;
    while (i < input.size() && !input[i].second.starts_with("## ")) {
        const auto& [number, line] = input[i++];
        if (line == declaration) declared = true;
        else require(!line.starts_with('|') && !has(plain(line), modal),
                     path + ":" + to_string(number) + ": obligation outside table");
    }
    require(i < input.size() && declared, path + ": no declared contracts");
    auto take = [&]() -> const string& {
        require(i < input.size(), "incomplete contract");
        return input[i++].second;
    };
    try {
        while (i < input.size()) {
            auto title = matches(take(), "^## (" + cid_pattern + ") (.+)$");
            require(!title.empty(), "malformed contract ID or heading");
            const auto& cid = title.front()[1];
            const auto& heading = title.front()[2];
            require(!has(masked(heading), modal), "obligation in title");
            require(!contracts.contains(cid), "duplicate contract " + cid);
            value(heading, "title");
            Json record = {{"document", path}, {"title", heading}};
            for (const auto& name : fields) {
                const auto& line = take();
                const auto token = "**" + name + "** ";
                require(line.starts_with(token), cid + ": expected " + name);
                auto v = line.substr(token.size());
                value(v, name);
                if (name == "Implementation") {
                    for (const auto& ref : split(v, ", ")) record[name].push_back(reference(ref));
                } else {
                    require(!has(plain(v), modal), cid + ": move normative text to the table");
                    record[name] = v;
                }
            }
            contracts[cid] = std::move(record);
            const auto header = i;
            require(cells(take()) == columns &&
                        std::ranges::all_of(cells(take()), [](const auto& s) { return full(s, "-{3,}"); }),
                    cid + ": invalid table header");
            while (i < input.size() && input[i].second.starts_with('|')) row(cid, cells(take()));
            require(i > header + 2, cid + ": empty requirement set");
            require(input[i - 1].first - input[header].first == i - header - 1,
                    cid + ": separated table rows");
        }
    } catch (const std::runtime_error& e) {
        throw std::runtime_error(path + ":" + to_string(input[i - 1].first) + ": " + e.what());
    }
}

Json Matrix::lock() const {
    require(!requirements.empty(), "empty requirement set");
    Json result = {{"schema", "sprezzatura-spec-1"}};
    for (const auto& [id, contract] : contracts.items()) result["contracts"][id] = digest(contract.dump());
    for (const auto& [id, row] : requirements.items())
        result["requirements"][id] = {row.at("modality"), digest(row.dump())};
    return result;
}

void Matrix::compare(const Json& previous, bool allow_additions) const {
    const auto current = lock();
    exact(previous, "schema contracts requirements");
    require(previous.at("schema") == current.at("schema"), "unsupported baseline");
    string errors;
    auto error = [&](const string& message) { errors += (errors.empty() ? "" : ", ") + message; };
    for (const string name : {"contracts", "requirements"}) {
        const auto& existing = previous.at(name);
        const auto& now = current.at(name);
        const bool rows = name == "requirements";
        require(existing.is_object() && !existing.empty(), "empty baseline");
        for (const auto& [key, stamp] : existing.items()) {
            require(full(key, rows ? rid_pattern : cid_pattern), "malformed baseline ID " + key);
            if (rows)
                require(stamp.is_array() && stamp.size() == 2 && stamp[0].is_string() &&
                            full(stamp[0].get<string>(), modal),
                        "invalid baseline modality " + key);
            require(sha(rows ? stamp[1] : stamp), "invalid baseline digest " + key);
            if (!now.contains(key)) error("removed " + key);
            else if (rows && now.at(key)[0] != stamp[0])
                error(key + ": modality " + stamp[0].get<string>() + " -> " + now.at(key)[0].get<string>());
            else if (now.at(key) != stamp) error("changed " + key);
        }
        if (!allow_additions)
            for (const auto& [key, _] : now.items())
                if (!existing.contains(key)) error("unregistered " + key);
    }
    require(errors.empty(), errors);
}

Json Matrix::trace(const Json& states) const {
    Json entries = requirements, reverse = Json::object();
    const Json defaults = {{"implementation", "UNKNOWN"}, {"verification_state", "NOT_RUN"},
                           {"disposition", "APPLY"}};
    for (auto& [rid, row] : entries.items()) {
        const auto& contract = contracts.at(row.at("contract").get<string>());
        auto refs = contract.at("Implementation").get<Paths>();
        refs.insert(contract.at("document").get<string>());
        refs.insert(row.at("source").get<string>());
        refs.insert(row.at("check").get<string>());
        for (const auto& path : refs) reverse[path].push_back(rid);
        row["verification"] = "V-" + rid;
        row.update(states.contains(rid) ? states.at(rid) : defaults);
    }
    return {{"requirements", entries}, {"contracts", contracts}, {"by_path", reverse}};
}

string regular(const fs::path& root, const string& name, bool attachment) {
    fs::path path = root;
    struct stat info {};
    for (const auto& part : split(name, "/")) {
        require(!part.empty() && part != "." && part != ".." &&
                    part.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
                                           "0123456789_.@+-") == string::npos,
                "unsafe reference '" + name + "'");
        path /= part;
        require(lstat(path.c_str(), &info) == 0, "cannot stat " + name);
        require(!S_ISLNK(info.st_mode), "linked path " + name);
    }
    require(S_ISREG(info.st_mode) && (!attachment || info.st_nlink == 1),
            "not a private regular file " + name);
    require(!attachment || info.st_size <= (1 << 20), "oversized input " + name);
    std::ifstream file(path, std::ios::binary);
    string data(info.st_size, '\0');
    require(file.read(data.data(), info.st_size) && file.peek() == EOF && !file.bad(),
            "failed or unstable read " + name);
    return data;
}

namespace {
// Only fixed Git operations and a validated full object ID reach exec.
string git(Strings args) {
    Strings command = {"git", "--no-replace-objects"};
    command.insert(command.end(), args.begin(), args.end());
    std::vector<char*> argv;
    for (auto& arg : command) argv.push_back(arg.data());
    argv.push_back(nullptr);
    int fd[2];
    require(pipe(fd) == 0, "pipe failed");
    const auto pid = fork();
    if (pid == 0) {
        close(fd[0]);
        if (dup2(fd[1], STDOUT_FILENO) < 0) _exit(126);
        if (fd[1] != STDOUT_FILENO) close(fd[1]);
        execvp(argv[0], argv.data());
        _exit(127);
    }
    close(fd[1]);
    string output;
    char buffer[8192];
    ssize_t n;
    while ((n = read(fd[0], buffer, sizeof(buffer))) != 0) {
        if (n > 0) output.append(buffer, n);
        else if (errno != EINTR) break;
    }
    close(fd[0]);
    require(pid > 0, "fork failed");
    int status;
    pid_t waited;
    do { waited = waitpid(pid, &status, 0); } while (waited < 0 && errno == EINTR);
    require(n == 0 && waited == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0,
            "git " + args.at(0) + " failed");
    return output;
}

string unquote(const string& s) {
    string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size()) {
            unsigned int byte;
            const auto start = s.data() + i + 1;
            if (std::from_chars(start, start + 2, byte, 16).ptr == start + 2) {
                out += char(byte);
                i += 2;
                continue;
            }
        }
        out += s[i];
    }
    utf8(out);
    return out;
}

bool has_anchor(const string& body, const string& anchor) {
    utf8(body);
    if (body.find("id=\"" + anchor + "\"") != string::npos) return true;
    for (const auto& heading : matches(body, R"((?m)^#+ (.+))")) {
        auto lower = icu::UnicodeString::fromUTF8(strip(heading[1]));
        lower.toLower(icu::Locale::getRoot());
        auto slug = replace(bytes(lower), R"([^\p{L}\p{N}_ -])", "");
        std::ranges::replace(slug, ' ', '-');
        if (slug == anchor) return true;
    }
    return false;
}
} // namespace

std::map<string, Paths> links(const fs::path& root, const Paths& paths) {
    Paths directories = {"."};
    for (const auto& path : paths)
        for (auto dir = fs::path(path).parent_path(); !dir.empty(); dir = dir.parent_path())
            directories.insert(dir.string());
    std::map<string, Paths> found;
    for (const auto& path : paths) {
        if (!path.ends_with(".md") || path.starts_with("components/core/") ||
            path.starts_with("studio/") || path.starts_with("records/evidence/") ||
            path.starts_with("docs/adr/") || path == "docs/migration/STATUS.md" ||
            path == "records/status-history.md") continue;
        auto& targets = found[path];
        const auto directory = path == "apps/native/README.md" ? fs::path{} : fs::path(path).parent_path();
        string fence;
        size_t i = 0;
        for (const auto& line : lines(regular(root, path))) {
            ++i;
            auto marker = matches(line, R"(^\s*(`{3,}|~{3,}))");
            if (!marker.empty()) {
                if (fence.empty()) fence = marker.front()[1];
                else if (marker.front()[1].starts_with(fence)) fence.clear();
                continue;
            }
            if (!fence.empty()) continue;
            for (const auto& hit : matches(replace(line, code, ""), R"(\]\(\s*<?([^)> \t]*))")) {
                auto href = unquote(hit[1]);
                const string pages_prefix = "https://limegs.github.io/sprezzatura/";
                auto hash = href.find('#');
                string target;
                if (href.starts_with(pages_prefix)) {
                    auto rel = href.substr(pages_prefix.size(),
                                           hash == string::npos ? string::npos : hash - pages_prefix.size());
                    while (!rel.empty() && rel.ends_with('/')) rel.pop_back();
                    if (rel.empty()) {
                        target = "docs/README.md";
                    } else if (paths.contains("docs/" + rel + ".md")) {
                        target = "docs/" + rel + ".md";
                    } else if (paths.contains("docs/" + rel + "/README.md")) {
                        target = "docs/" + rel + "/README.md";
                    } else {
                        target = "docs/" + rel;
                    }
                } else {
                    if (has(href, "^(?:https?://|mailto:)")) continue;
                    auto file = href.substr(0, hash);
                    target = file.empty() ? path : (directory / file).lexically_normal().string();
                    if (target.size() > 1 && target.ends_with('/')) target.pop_back();
                }
                const auto label = path + ":" + to_string(i) + ": ";
                require(!href.empty() && (paths.contains(target) || directories.contains(target)),
                        label + "broken destination '" + href + "'");
                if (hash != string::npos && hash + 1 < href.size() && target.ends_with(".md"))
                    require(has_anchor(regular(root, target), href.substr(hash + 1)),
                            label + "missing anchor " + href);
                targets.insert(target);
            }
        }
    }
    return found;
}

Matrix collect(bool creating_lock) {
    const auto tracked = split(git({"ls-files", "-z"}), string(1, '\0'));
    Paths paths, docs, disk;
    for (const auto& name : tracked) {
        if (!name.empty()) paths.insert(name);
        if (name.starts_with("docs/specs/") && name.ends_with(".md")) docs.insert(name);
    }
    require(!docs.empty(), "no specification documents");
    for (const auto& entry : fs::recursive_directory_iterator("docs/specs"))
        if (entry.path().string().ends_with(".md")) disk.insert(entry.path().string());
    require(disk == docs, "stage all specification documents");
    Matrix matrix(paths);
    for (const auto& path : docs) matrix.parse(path, regular(".", path));
    if (creating_lock) paths.insert(baseline);
    const auto targets = links(".", paths);
    const string standard = "docs/specification.md";
    require(targets.at("README.md").contains(standard) && targets.at("AGENTS.md").contains(standard),
            "missing specification policy link");
    docs.insert({"docs/glossary.md", "docs/imports.md", "docs/spec-audit.md"});
    for (const auto& doc : docs)
        require(targets.at(standard).contains(doc), "missing index entry for " + doc);
    Paths visited;
    Strings pending = {"AGENTS.md", "README.md"};
    while (!pending.empty()) {
        auto path = pending.back();
        pending.pop_back();
        if (visited.insert(path).second && targets.contains(path))
            for (const auto& next : targets.at(path)) pending.push_back(next);
    }
    for (const auto& [doc, _] : targets)
        if (!visited.contains(doc))
            matrix.warnings.push_back(doc + ": no direct Markdown route from the root guides");
    const auto trace = matrix.trace();
    for (const auto& [path, _] : trace.at("by_path").items()) regular(".", path);
    return matrix;
}

Json previous_lock(const string& base) {
    require(full(base, "[a-f0-9]{40}"), "expected full Git commit ID");
    require(git({"cat-file", "-t", base}) == "commit\n", "base is not a commit");
    return decode(git({"cat-file", "blob", base + ":" + baseline}));
}

string snapshot(const fs::path& root, const Paths& paths) {
    Json files = Json::object();
    for (const auto& p : paths) {
        if (excluded(p)) continue;
        const auto data = regular(root, p);
        const auto mode = fs::symlink_status(root / p).permissions();
        files[p] = {(mode & fs::perms(0111)) != fs::perms::none, digest(data)};
    }
    return digest(files.dump());
}

Json pins(const Matrix& matrix) {
    Json hashes = Json::object();
    for (const auto& p : matrix.documents) hashes[p] = digest(regular(".", p));
    return {{"source_sha256", snapshot(".", matrix.paths)},
            {"specification_sha256", digest(hashes.dump())},
            {"baseline_sha256", digest(regular(".", baseline))}};
}

namespace {
// Keep exact decimal counts outside the JSON library's fixed-width number types.
// Only the three count fields may be numbers. Leave JSON strings and their escapes intact.
Json decode_result(string raw, Strings& counts) {
    bool quoted = false;
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '"') quoted = !quoted;
        else if (quoted) {
            if (raw[i] == '\\') ++i;
        } else if (raw[i] == '-' || (raw[i] >= '0' && raw[i] <= '9')) {
            const size_t start = i;
            while (i + 1 < raw.size() && raw[i + 1] >= '0' && raw[i + 1] <= '9') ++i;
            require(i + 1 < raw.size() && raw.find_first_of(",} \t\r\n", i + 1) == i + 1,
                    "invalid count");
            auto token = raw.substr(start, i + 1 - start);
            if (token == "-0") token = "0";
            // Python 3.12 limits decimal integers to 4300 digits by default.
            require(counts.size() < 3 && token.size() <= 4300 && token.front() != '-' &&
                        (token.size() == 1 || token.front() != '0'),
                    "invalid count");
            raw[start] = char('0' + counts.size());
            std::fill(raw.begin() + start + 1, raw.begin() + i + 1, ' ');
            counts.push_back(std::move(token));
        }
    }
    return decode(raw);
}

void artifact(const fs::path& directory, const Json& record, const Json& row, const Json& expected) {
    const auto name = record.at("evidence").get<string>();
    require(name.ends_with(".json"), "expected JSON result");
    const auto raw = regular(directory, name, true);
    require(record.at("sha256") == digest(raw), "wrong evidence digest");
    Strings counts;
    const auto data = decode_result(raw, counts);
    exact(data, "requirement verification check verification_state executed skipped failed observation "
                "source_sha256 specification_sha256 baseline_sha256 environment");
    for (const string key : {"requirement", "verification", "verification_state"})
        require(data.at(key) == record.at(key), "result mismatch: " + key);
    for (const auto& [key, val] : expected.items())
        require(data.at(key) == val, "result mismatch: " + key);
    require(data.at("check") == row.at("check"), "wrong verification reference");
    value(data.at("observation").get<string>(), "observation");
    auto count = [&](const string& key) -> const string& {
        const auto& c = data.at(key);
        require(c.is_number_unsigned(), "invalid " + key + " count");
        return counts.at(c.get<size_t>());
    };
    const auto& executed = count("executed");
    const auto& failed = count("failed");
    require(executed != "0" && count("skipped") == "0" &&
                (failed.size() < executed.size() || (failed.size() == executed.size() && failed <= executed)),
            "incomplete result");
    require((failed == "0") == (record.at("verification_state") == "PASS"), "result disagrees with outcome");
}
} // namespace

Json evidence(const string& raw, const fs::path& directory, const Matrix& matrix,
              const Json& current, const Json& expected) {
    exact(expected, "source_sha256 specification_sha256 baseline_sha256 environment");
    value(expected.at("environment").get<string>(), "environment");
    const auto envelope = decode(raw);
    exact(envelope, "schema source_sha256 specification_sha256 baseline_sha256 environment records");
    require(envelope.at("schema") == "sprezzatura-evidence-1", "unknown evidence format");
    for (const auto& [key, val] : expected.items()) {
        if (key != "environment")
            require(sha(val) && current.at(key) == val, "stale pin: " + key);
        require(envelope.at(key) == val, "unexpected " + key);
    }
    const auto& records = envelope.at("records");
    require(records.is_array() && !records.empty(), "empty evidence");
    Json result = Json::object();
    bool applied = false;
    for (const auto& rec : records) {
        require(rec.contains("requirement") && rec.at("requirement").is_string(), "invalid record");
        const auto id = rec.at("requirement").get<string>();
        require(matrix.requirements.contains(id) && !result.contains(id),
                "unknown or duplicate requirement " + id);
        const auto& row = matrix.requirements.at(id);
        const auto state = rec.at("verification_state").get<string>();
        const bool ran = state == "PASS" || state == "FAIL";
        const string keys = "requirement verification verification_state disposition implementation";
        exact(rec, keys + (ran ? " evidence sha256" : " reason"));
        require(rec.at("verification") == "V-" + id, "wrong verification ID");
        const auto impl = rec.at("implementation").get<string>();
        const auto how = rec.at("disposition").get<string>();
        require(Paths{"NOT_STARTED", "IN_PROGRESS", "IMPLEMENTED", "BLOCKED", "UNKNOWN"}.contains(impl),
                "invalid implementation state");
        require(Paths{"NOT_RUN", "PASS", "FAIL", "BLOCKED", "UNKNOWN"}.contains(state),
                "invalid verification state");
        if (how == "APPLY") applied = true;
        else {
            const auto modality = row.at("modality").get<string>();
            require(state == "NOT_RUN" && ((modality == "MAY" && how == "OMIT") ||
                                           (modality.starts_with("SHOULD") && how == "DEVIATE")),
                    "invalid omission or deviation");
            if (how == "DEVIATE") {
                auto parts = split(rec.at("reason").get<string>(), " Impact: ");
                require(parts.size() == 2, "missing rationale or impact");
                for (const auto& part : parts) value(part, "justification");
            }
        }
        if (ran) {
            require(impl == "IMPLEMENTED" || (state == "FAIL" && impl != "NOT_STARTED"),
                    "unsupported execution claim");
            artifact(directory, rec, row, expected);
        } else value(rec.at("reason").get<string>(), "reason");
        result[id] = rec;
        result[id].erase("requirement");
        result[id].erase("verification");
    }
    require(applied, "no applicable records");
    return result;
}
} // namespace specs
