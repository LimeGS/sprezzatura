#include "matrix.hpp"
#include "native_routes.hpp"

#include <fcntl.h>
#include <openssl/evp.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <set>
#include <string_view>

namespace matrix {
namespace {
using routes::blank;
using routes::require;
using routes::Row;
using Names = std::set<string>;
using Identity = std::pair<dev_t, ino_t>;
constexpr size_t limit = 16 << 20;
constexpr const char* columns[] = {"C_contract", "C_UI_API_MCP", "C_execution", "C_science"};

struct Descriptor {
    int fd;
    ~Descriptor() { if (fd >= 0) close(fd); }
};

enum class Read { text, document, product, digest };
struct File {
    Identity id;
    string raw, sha;
};

// Open each path component without following links. Hash, parse and identify the same open file.
File load(const fs::path& root, const string& name, Read mode = Read::text) {
    const fs::path path(name);
    require(!path.is_absolute() && !name.empty() && name.find('\0') == string::npos &&
            path.generic_string() == name && path.lexically_normal().string() == name,
            "invalid evidence path");
    Descriptor file{open(root.c_str(), O_DIRECTORY | O_RDONLY | O_CLOEXEC)};
    require(file.fd >= 0, "cannot open evidence directory");
    for (const auto& part : path) {
        require(part != ".." && part != "." && !part.empty(), "invalid evidence path");
        int child = openat(file.fd, part.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
        require(child >= 0, "cannot open evidence: " + name);
        close(file.fd);
        file.fd = child;
    }
    struct stat st{};
    require(fstat(file.fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0, "invalid file: " + name);
    const auto size = static_cast<size_t>(st.st_size);
    require(mode != Read::document || (size <= limit && path.extension() == ".json"),
            "invalid operation evidence document");
    File result{{st.st_dev, st.st_ino}, {}, {}};
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    require(ctx && EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr), "SHA-256 init");
    std::array<char, 65536> buffer;
    const bool product = mode == Read::product;
    bool null_prefix = false;
    size_t total = 0, spaces = 0;
    while (auto n = read(file.fd, buffer.data(), buffer.size())) {
        require(n > 0 && size_t(n) <= size - total, "evidence read failed");
        require(EVP_DigestUpdate(ctx.get(), buffer.data(), n), "SHA-256 update");
        std::string_view block(buffer.data(), n);
        if (mode == Read::product) {
            // Inspect structured products of any size. Stream binary products and leading padding.
            if (!total) {
                if (block.starts_with("\xef\xbb\xbf")) block.remove_prefix(3);
                else if (block.starts_with("\xff\xfe") || block.starts_with("\xfe\xff")) block.remove_prefix(2);
                else if (block.starts_with(std::string_view("\0\0\xfe\xff", 4))) block.remove_prefix(4);
            }
            const auto start = block.find_first_not_of(std::string_view(" \t\r\n\0", 5));
            null_prefix |= block.substr(0, start).find('\0') != string::npos;
            if (start != string::npos) {
                block.remove_prefix(start);
                mode = block.front() == '{' || block.front() == '[' ? Read::text : Read::digest;
                require(mode != Read::text || !null_prefix, "invalid JSON product prefix");
            }
        }
        if (product && mode == Read::text) {
            // Restore spaces inside strings, but never allocate a trailing run of padding.
            const auto end = block.find_last_not_of(' ');
            if (end != string::npos) {
                result.raw.append(spaces, ' ').append(block.substr(0, end + 1));
                spaces = 0;
                block.remove_prefix(end + 1);
            }
            spaces += block.size();
        } else if (mode == Read::text || mode == Read::document) {
            result.raw.append(block);
        }
        total += n;
    }
    unsigned char bytes[32];
    require(total == size && EVP_DigestFinal_ex(ctx.get(), bytes, nullptr), "incomplete evidence read");
    for (auto byte : bytes) {
        constexpr char hex[] = "0123456789abcdef";
        result.sha += hex[byte >> 4];
        result.sha += hex[byte & 15];
    }
    return result;
}

// The DOM loses duplicate keys and converts overflowing integer tokens to floating point.
struct EvidenceTokens : nlohmann::json_sax<Json> {
    std::vector<Names> keys;
    size_t depth = 0;
    bool start_array(size_t) override { return ++depth <= 256; }
    bool end_array() override { --depth; return true; }
    bool start_object(size_t) override { keys.emplace_back(); return ++depth <= 256; }
    bool end_object() override { keys.pop_back(); --depth; return true; }
    bool key(string_t& name) override { return keys.back().insert(name).second; }
    bool number_float(number_float_t, const string_t& token) override {
        return token.find_first_of(".eE") != string_t::npos;
    }
    bool number_integer(number_integer_t) override { return true; }
    bool number_unsigned(number_unsigned_t) override { return true; }
    bool null() override { return true; }
    bool boolean(bool) override { return true; }
    bool string(string_t&) override { return true; }
    bool binary(binary_t&) override { return false; }
    bool parse_error(size_t, const string_t&, const Json::exception&) override { return false; }
};

Json parse(const string& raw) {
    EvidenceTokens tokens;
    require(raw.find('\0') == string::npos && Json::sax_parse(raw, &tokens), "invalid JSON evidence");
    return Json::parse(raw);
}

std::vector<Row> csv(const string& raw, std::initializer_list<const char*> required) {
    constexpr auto headers = "invalid Studio matrix headers";
    constexpr auto width = "invalid Studio matrix row width";
    require(raw.find('\0') == string::npos, "invalid Studio matrix");
    (void)Json(raw).dump();  // Validate UTF-8, including unused columns.
    std::vector<Row> rows;
    std::vector<string> header, fields;
    size_t i = 0;
    while (i < raw.size()) {
        if (raw[i] == '\r' || raw[i] == '\n') {
            require(!header.empty(), headers);
            ++i;
            continue;
        }
        for (;;) {
            string field;
            if (i < raw.size() && raw[i] == '"') {
                ++i;
                for (;;) {
                    const auto end = raw.find('"', i);
                    require(end != string::npos, width);
                    field.append(raw, i, end - i);
                    i = end + 1;
                    if (i == raw.size() || raw[i] != '"') break;
                    field += raw[i++];
                }
            } else {
                const auto end = std::min(raw.find_first_of(",\r\n\"", i), raw.size());
                field = raw.substr(i, end - i);
                i = end;
            }
            fields.push_back(std::move(field));
            if (i == raw.size() || raw[i] == '\r' || raw[i] == '\n') break;
            require(raw[i++] == ',', width);
        }
        if (header.empty()) {
            header.swap(fields);
            const Names names(header.begin(), header.end());
            require(names.size() == header.size(), headers);
            for (auto key : required) require(names.contains(key), headers);
        } else {
            require(fields.size() == header.size(), width);
            Row row;
            for (size_t j = 0; j < header.size(); ++j) row.emplace(header[j], std::move(fields[j]));
            rows.push_back(std::move(row));
            fields.clear();
        }
    }
    require(!header.empty(), headers);
    return rows;
}

bool hash(const string& value) {
    return value.size() == 64 && value.find_first_not_of("0123456789abcdef") == string::npos;
}

const string& text(const Json& value) { return value.get_ref<const string&>(); }

bool success(const Json& receipt) {
    const auto& code = receipt.at("exit");
    return code.is_number_integer() && code == 0;
}

bool positive_integer(const Json& value) {
    return value.is_number_unsigned() ? value.get<Json::number_unsigned_t>() > 0 :
           value.is_number_integer() && value.get<Json::number_integer_t>() > 0;
}
}  // namespace

bool valid_multigpu(const Json& report, const string& head) {
    try {
        const auto& devices = report.at("devices");
        const auto& trials = report.at("trials");
        const auto& field = report.at("field_sha256");
        if (report.at("candidate") != head || blank(text(report.at("torch"))) ||
            blank(text(report.at("cuda"))) || !hash(text(field)) || devices.size() != 2 ||
            !trials.is_array() || trials.size() != 4 ||
            trials.at(2).at("end_checkpoint") != trials.at(3).at("start_checkpoint")) return false;
        Names boards;
        for (auto key : {"cuda:0", "cuda:1"}) {
            const auto& device = devices.at(key);
            const auto& uuid = text(device.at("uuid_sha256"));
            if (!hash(uuid) || !boards.insert(uuid).second || blank(text(device.at("model")))) return false;
        }
        struct Trial { size_t width, first, last; };
        constexpr Trial cases[] = {{1, 0, 3}, {2, 0, 3}, {1, 0, 1}, {2, 1, 3}};
        for (size_t i = 0; i < trials.size(); ++i) {
            const auto [width, first, last] = cases[i];
            const auto& row = trials.at(i);
            const auto& start = text(row.at("start_checkpoint"));
            const auto& end = text(row.at("end_checkpoint"));
            const auto& sweeps = row.at("sweeps");
            const auto& solves = row.at("solves");
            const auto& peaks = row.at("peak_allocated_bytes");
            const auto& elapsed = row.at("elapsed");
            if (!hash(start) || !hash(end) || start == end ||
                !sweeps.is_array() || sweeps.size() != last - first + 1 ||
                row.at("status") != (last == 1 ? "CHECKPOINTED_STOP" : "SWEEP_BUDGET_REACHED") ||
                row.at("local_solves_converged") != true || solves.size() != width || peaks.size() != width ||
                !hash(text(row.at("field_sha256"))) || (last == 3 && row.at("field_sha256") != field) ||
                !(positive_integer(elapsed) || (elapsed.is_number_float() &&
                  std::isfinite(elapsed.get<double>()) && elapsed.get<double>() > 0)))
                return false;
            for (size_t s = first; s <= last; ++s) {
                const auto& sweep = sweeps.at(s - first);
                if (!sweep.is_number_integer() || sweep != s) return false;
            }
            size_t remaining = (last - first) * 12;  // 20 x 16 x 16 volume, chunk size 8.
            for (size_t j = 0; j < width; ++j) {
                const auto key = "cuda:" + std::to_string(j);
                const auto& count = solves.at(key);
                const auto& peak = peaks.at(key);
                if (!positive_integer(count) || count.get<Json::number_unsigned_t>() > remaining ||
                    !positive_integer(peak)) return false;
                remaining -= count.get<size_t>();
            }
            if (remaining) return false;
        }
        return true;
    } catch (const Json::exception&) {
        return false;
    }
}

namespace {
bool valid_artifacts(const fs::path& folder, const Json& item, const string& check, const string& head) {
    const auto& artifacts = item.at("artifacts");
    if (item.at("status") != "PASS" || item.at("revision") != head || !artifacts.is_object()) return false;
    bool matched = false;
    for (const auto& [name, expected] : artifacts.items()) {
        auto suffix = fs::path(name).extension().string();
        for (char& c : suffix) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        const auto file = load(folder, name, suffix == ".json" ? Read::text : Read::digest);
        if (expected != file.sha) return false;
        if (suffix != ".json") continue;
        const auto receipt = parse(file.raw);
        if (!receipt.is_object() || receipt.value("check", Json{}) != check) continue;
        if (receipt.at("candidate") != head || receipt.at("status") != "PASS") return false;
        if (check == "multigpu") {
            const auto& measurement = receipt.at("measurement");
            const auto log = fs::path(name).replace_filename("multigpu.log").string();
            if (receipt.at("name") != check || receipt.at("backend") != "multi-gpu" || !success(receipt) ||
                receipt.at("log") != "multigpu.log" || !valid_multigpu(measurement, head)) return false;
            const auto raw = load(folder, log);
            // A JSON number and a boolean, or 1 and 1.0, are distinct measurements.
            if (receipt.at("sha256") != raw.sha || artifacts.at(log) != raw.sha ||
                parse(raw.raw).dump() != measurement.dump()) return false;
        }
        matched = true;
    }
    return matched;
}

bool has(const Json& value, std::initializer_list<const char*> keys) {
    return std::ranges::all_of(keys, [&](auto key) { return value.contains(key); });
}

string normalized(string value) {
    size_t start = string::npos, end = 0;
    for (size_t i = 0; i < value.size();) {
        size_t j = i + 1;
        while (j < value.size() && (value[j] & 0xc0) == 0x80) ++j;
        if (!blank(std::string_view(value).substr(i, j - i))) {
            require(j == i + 1, "invalid status token");
            start = std::min(start, i);
            end = j;
        }
        if (value[i] >= 'a' && value[i] <= 'z') value[i] -= 'a' - 'A';
        i = j;
    }
    return end ? value.substr(start, end - start) : "";
}

bool host_observation(const Json& data) {
    return data.value("scope", Json{}) == "route comparison only" ||
           has(data, {"historical_path", "historical_check", "disposition"}) ||
           data.contains("profile_checks_passed") || has(data, {"cli", "dispatch", "endpoint"}) ||
           has(data, {"group", "rows", "inventory"}) || has(data, {"operation_id", "host_path", "status"}) ||
           has(data, {"record_sha256", "workspace_sha256"});
}

bool contains_observation(const Json& data) {
    if (data.is_object() && host_observation(data)) return true;
    return data.is_structured() && std::ranges::any_of(data, contains_observation);
}

bool incomplete(const Json& data, bool receipt = false, bool results = false) {
    static const Names kinds = {"CHECKPOINT", "FILE_CHANGE", "RESPONSE", "ROUTE", "CLASSIFICATION"};
    static const Names statuses = {
        "HOST_CHECKS_PASSED", "ROUTE_ONLY", "CLASSIFICATION_ONLY", "INCONCLUSIVE", "PENDING",
        "UNVERIFIED", "PAUSED", "RUNNING", "SWEEP_BUDGET_REACHED", "CHECKPOINTED_STOP", "PARTIAL",
        "INCOMPLETE", "RESOURCE_UNAVAILABLE", "NATIVE_FINISHED_PENDING_QUALITY_VALIDATION",
        "NOT_EVALUATED", "UNMEASURED", "ERROR", "NOT_RUN", "BLOCKED", "FAIL", "FAILED", "SKIP",
        "SKIPPED", "CANCELLED"};
    if (data.is_array())
        return std::ranges::any_of(data, [results](const Json& row) { return incomplete(row, false, results); });
    if (results && data.is_string()) {
        const auto status = normalized(text(data));
        return status.ends_with("_DIAGNOSTIC") || statuses.contains(status) || kinds.contains(status);
    }
    if (!data.is_object()) return false;
    if (host_observation(data) || kinds.contains(normalized(data.value("kind", ""))) ||
        (data.contains("status") && (!data.at("status").is_string() || incomplete(data.at("status"), false, true))) ||
        data.value("skipped", Json(false)) != false || data.value("fallback", Json(false)) != false ||
        data.value("delivery_verified", Json(true)) != true ||
        (has(data, {"requested_backend", "backend"}) && data.at("requested_backend") != data.at("backend")))
        return true;
    // Current results can be indexed by operation ID at any depth. A restart may retain prior pauses.
    for (const auto& [key, child] : data.items()) {
        if (key == "history") {
            if (contains_observation(child)) return true;
            continue;
        }
        if (receipt && key == "products") continue;  // Path-to-digest bindings are verified separately.
        if (key != "checks") {
            const bool indexed = key.starts_with("wf.") || key == "result" || key == "results" || key == "operations";
            // Preserve result context through nested maps and arrays. File names are metadata.
            if (incomplete(child, false, indexed || (results && key != "files"))) return true;
            continue;
        }
        for (const auto& check : child)
            if (check.is_string() ? normalized(text(check)) != "PASS" :
                check == false || check.is_null() || incomplete(check, false, true)) return true;
    }
    return false;
}

Json document(const fs::path& folder, const Json& reference) {
    const auto file = load(folder, text(reference.at("path")), Read::document);
    require(reference.at("sha256") == file.sha, "operation evidence digest mismatch");
    auto result = parse(file.raw);
    require(result.is_object(), "operation evidence must be an object");
    return result;
}

void check_content(const string& raw) {
    if (raw.empty()) return;
    // A bracketed log level in captured stdout cannot start a JSON array.
    if (raw.front() == '[') {
        const auto end = raw.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ", 1);
        if (end > 1 && end != string::npos && raw.compare(end, 2, "] ") == 0) return;
    }
    const auto data = parse(raw);
    require(!incomplete(data), "incomplete operation or host observation");
    if (!data.is_object()) return;
    const auto schema = data.value("schema", "");
    require(!schema.starts_with("sprezzatura-operation-") && !schema.starts_with("sprezzatura-host-operation-") &&
            !schema.starts_with("winding-field-studio/cli-contract") &&
            !has(data, {"campaign", "checks", "integrated_candidate"}) &&
            !has(data, {"image_id", "contract_digest", "revision"}), "campaign metadata cannot be a product");
}

struct Reserved {
    Names paths, hashes, attempts;
    std::set<Identity> used;

    void add(const Json& ref) {
        paths.insert(text(ref.at("path")));
        hashes.insert(text(ref.at("sha256")));
    }
};

void verify_job(const fs::path& folder, const Json& job, Json binding, const string& required, Reserved& reserved) {
    static const Names controls = {
        "state.json", "compatibility.csv", "compatibility-59.csv", "operation-checks.json",
        "cli-contract.snapshot.json", "runtime.lock.json", "coverage-matrix.csv", "workflow-inventory.json",
        "runtime-capabilities.json", "host-routes-60.json"};
    const auto& attempt = text(job.at("attempt"));
    const auto& backend = text(job.at("backend"));
    const auto& products = job.at("products");
    binding.update({{"attempt", attempt}, {"backend", backend}, {"products", products},
                    {"status", "PASS"}, {"skipped", false}});
    const auto bound = [&](const Json& doc) {
        for (const auto& [key, value] : binding.items()) if (doc.at(key) != value) return false;
        return !incomplete(doc, true);
    };
    require(!blank(attempt) && !reserved.attempts.contains(attempt) && !blank(backend) &&
            job.at("schema") == "sprezzatura-operation-execution-v1" && bound(job) && success(job) &&
            job.at("fallback") == false && job.at("requested_backend") == backend &&
            products.is_object() && !products.empty(), "unverified operation execution");
    std::set<Identity> identities;
    for (const auto& [name, expected] : products.items()) {
        const auto file = load(folder, name, Read::product);
        require(expected == file.sha && !reserved.paths.contains(name) && !controls.contains(fs::path(name).filename()) &&
                !reserved.hashes.contains(file.sha) && !reserved.used.contains(file.id) &&
                identities.insert(file.id).second, "reused or invalid operation product");
        check_content(file.raw);
    }
    const auto verdict = document(folder, job.at("assessment"));
    const auto& checks = verdict.at("checks");
    require(verdict.at("schema") == "sprezzatura-operation-assessment-v1" && bound(verdict) &&
            verdict.at("reopened") == true && checks.is_object() && checks.at(required) == "PASS",
            "missing scientific assessment");
    for (const auto& [key, result] : checks.items())
        require(!blank(key) && result == "PASS", "invalid scientific check");
    reserved.attempts.insert(attempt);
    reserved.used.merge(identities);
}

Row commands(const Json& contract, const Names& ids, const Json& required, const string& reviewed) {
    Row result;
    Names checks;
    for (const auto& row : csv(reviewed, {"operation_id", "host_path", "host_digest"})) {
        const auto& op = row.at("operation_id");
        const auto& check = text(required.at(op));
        require(ids.contains(op) && contract.at("contract_digest") == row.at("host_digest") &&
                result.emplace(op, row.at("host_path")).second && !blank(check) && checks.insert(check).second,
                "inconsistent operation checks");
    }
    require(result.size() == ids.size() && result.size() == required.size() && result.size() == 60,
            "incomplete reviewed inventory");
    Names deployed;
    for (const auto& operation : contract.at("operations")) {
        const auto& op = text(operation.at("operation_id"));
        const auto& invocation = operation.at("invocation");
        require(invocation.is_array() && deployed.insert(op).second, "invalid deployed invocation");
        string command;
        for (const auto& token : invocation) {
            require(!blank(text(token)), "empty command token");
            if (!command.empty()) command += ' ';
            command += text(token);
        }
        if (command.empty()) command = text(operation.at("module"));
        require(command == result.at(op), "unexpected deployed command");
    }
    require(deployed == ids, "inconsistent deployed inventory");
    return result;
}

void operations(Gaps& gaps, const fs::path& folder, const string& head, const Names& ids, const Names& claims,
                const Json& state, const Json& contract, const Json& runtime, const Json& pins, const string& state_sha) {
    const auto& campaign = text(state.at("campaign"));
    const auto& index = state.at("operation_evidence");
    const auto& receipts = index.at("receipts");
    const auto& image = text(runtime.at("image_id"));
    require(!blank(campaign) && receipts.is_object() && receipts.size() == claims.size() &&
            contract.at("runtime_identity").dump() == runtime.dump() &&
            image.starts_with("sha256:") && hash(image.substr(7)), "invalid operation evidence inventory");
    for (const auto& op : claims) require(receipts.contains(op), "missing operation receipt");
    const auto reviewed = load("records", "compatibility.csv");
    const auto checks = load("records", "operation-checks.json");
    const auto required = parse(checks.raw);
    const auto paths = commands(contract, ids, required, reviewed.raw);
    Reserved reserved;
    reserved.hashes = {state_sha, checks.sha, reviewed.sha, load("records", "compatibility-59.csv", Read::digest).sha,
                       load("records", "evidence/host-routes-60.json", Read::digest).sha};
    for (const auto& [key, sha] : pins.items()) {
        require(index.at(key) == sha, "inconsistent operation pin");
        reserved.hashes.insert(text(sha));
    }
    for (const auto& check : state.at("checks")) {
        if (!check.contains("artifacts") || !check.at("artifacts").is_object()) continue;
        for (const auto& [name, sha] : check.at("artifacts").items()) {
            reserved.paths.insert(name);
            if (sha.is_string()) reserved.hashes.insert(text(sha));
        }
    }
    // Reserve every execution and assessment before considering any product.
    std::map<string, Json> jobs;
    for (const auto& op : claims) {
        try {
            const auto& ref = receipts.at(op);
            auto job = document(folder, ref);
            reserved.add(ref);
            reserved.add(job.at("assessment"));
            jobs.emplace(op, std::move(job));
        } catch (const std::exception&) {
            gaps.push_back(op + ":invalid operation evidence");
        }
    }
    for (const auto& [op, job] : jobs) {
        try {
            verify_job(folder, job, {{"operation_id", op}, {"candidate", head}, {"campaign", campaign},
                                     {"image_id", image}, {"contract_digest", contract.at("contract_digest")},
                                     {"runtime_sha256", pins.at("runtime_sha256")}, {"command", paths.at(op)}},
                       text(required.at(op)), reserved);
        } catch (const std::exception&) {
            gaps.push_back(op + ":invalid operation evidence");
        }
    }
}
}  // namespace

Gaps gaps(const fs::path& folder, const fs::path& deployment, const string& head, const Json& trees) {
    const auto campaign = load(folder, "state.json");
    Json state;
    try {
        state = parse(campaign.raw);
        if (!state.at("integrated_candidate").is_object() || !state.at("checks").is_object() ||
            !state.at("phase").is_string()) return {"invalid campaign state"};
    } catch (const std::exception&) {
        return {"invalid campaign state"};
    }
    const auto matrix = load(folder, "compatibility.csv");
    Gaps result;
    Names ids, claims;
    size_t rows = 0;
    try {
        for (const auto& row : csv(matrix.raw, {"operation_id", "C_contract", "C_UI_API_MCP", "C_execution", "C_science"})) {
            const auto& op = row.at("operation_id");
            ++rows;
            if (!blank(op)) ids.insert(op);
            for (auto key : columns) if (row.at(key) != "PASS") result.push_back(op + ":" + key);
            if (row.at("C_execution") == "PASS" || row.at("C_science") == "PASS") claims.insert(op);
        }
    } catch (const std::runtime_error& error) {
        return {error.what()};
    } catch (const Json::exception&) {
        return {"invalid Studio matrix"};
    }
    Json contract, runtime;
    Json pins = {{"matrix_sha256", matrix.sha}};
    Names deployed;
    size_t count = 0;
    const bool installed = fs::exists(deployment / "cli-contract.snapshot.json");
    if (installed) {
        try {
            const auto snapshot = load(deployment, "cli-contract.snapshot.json");
            pins["contract_sha256"] = snapshot.sha;
            contract = parse(snapshot.raw);
            if (!contract.is_object() || (contract.contains("operations") && !contract.at("operations").is_array()))
                return {"invalid Studio contract"};
            if (contract.contains("operations")) {
                for (const auto& op : contract.at("operations")) {
                    ++count;
                    deployed.insert(text(op.at("operation_id")));
                }
            }
        } catch (const std::exception&) {
            return {"invalid Studio contract"};
        }
    }
    if (ids.empty() || ids.size() != rows || ids.size() != count || ids != deployed)
        result.emplace_back("incomplete Studio inventory");
    const auto& candidate = state.at("integrated_candidate");
    if (candidate.value("monorepo", Json{}) != head) result.emplace_back("monorepo revision changed");
    if (candidate.value("component_trees", Json{}) != trees) result.emplace_back("component trees changed");
    if (installed) {
        try {
            const auto lock = load(deployment, "runtime.lock.json");
            pins["runtime_sha256"] = lock.sha;
            runtime = parse(lock.raw);
            require(runtime.dump() == contract.at("runtime_identity").dump() && runtime.at("revision") == head &&
                    runtime.at("variant") == "cuda" && runtime.at("contract_digest") == contract.at("contract_digest"),
                    "runtime mismatch");
            for (const auto& [name, tree] : trees.items())
                require(runtime.at(name).at("source_tree") == tree, "source mismatch");
        } catch (const std::exception&) {
            result.emplace_back("Studio runtime does not match candidate");
        }
    }
    if (!claims.empty()) {
        try {
            operations(result, folder, head, ids, claims, state, contract, runtime, pins, campaign.sha);
        } catch (const std::exception&) {
            result.emplace_back("missing or inconsistent operation evidence inventory");
        }
    }
    for (auto check : {"real-scroll-qualification", "macos-arm64", "playwright-oidc-stack",
                       "gpu-slim-hardware", "multigpu"}) {
        try {
            if (valid_artifacts(folder, state.at("checks").at(check), check, head)) continue;
        } catch (const std::exception&) {
            // A malformed artifact keeps its gate open; still inspect the remaining gates.
        }
        result.emplace_back(check);
    }
    if (state.at("phase") != "P12") result.push_back("first open phase " + text(state.at("phase")));
    return result;
}
}  // namespace matrix
