#include "specs.hpp"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <pthread.h>
#include <source_location>
#include <sstream>
#include <stdexcept>

namespace specs {
namespace {
using std::string;
const string subject = "The reader MUST reject duplicate keys.";
const string acceptance = "Parsing a repeated field yields a duplicate key error.";
const string row = "| DOC-001 | `guide.md` | " + subject + " | " + acceptance + " | TEST | `case.py` |";
const string sample = string("# Controlled data\n\n") + declaration + R"(

## C-DOC-001 Read the input

**Scope** Read the supplied JSON document.
**Inputs** One immutable UTF-8 buffer.
**Preconditions** Supply a complete document.
**Postconditions** Return decoded values.
**Invariants** Retain the input bytes.
**Failures** Reject duplicate fields before use.
**Effects** Allocate memory for the result.
**Implementation** `code.py`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
)" + row + "\n";
const Paths paths = {"code.py", "guide.md", "case.py"};
const Json identity = {{"environment", "linux/x86_64 CPU Python 3.12"},
                       {"source_sha256", string(64, 'a')}, {"specification_sha256", string(64, 'b')},
                       {"baseline_sha256", string(64, 'c')}};

struct Workspace {
    fs::path root;
    Workspace() {
        string name = "build/repo/specs-test-XXXXXX";
        require(mkdtemp(name.data()) != nullptr, "cannot create test directory");
        root = fs::absolute(name);
    }
    ~Workspace() {
        std::error_code ec;
        fs::remove_all(root, ec);
    }
};

void write(const fs::path& path, const string& data) {
    std::ofstream file(path, std::ios::binary);
    file << data;
    file.close();
    require(!file.fail(), "cannot write test data");
}

void rejects(auto fn, const string& diagnostic = "", std::source_location here = std::source_location::current()) {
    try {
        fn();
    } catch (const std::exception& e) {
        require(string(e.what()).find(diagnostic) != string::npos, "unexpected error: " + string(e.what()));
        return;
    }
    throw std::runtime_error("accepted invalid input at specs_test.cpp:" + std::to_string(here.line()));
}

string change(string s, const string& old, const string& replacement) {
    auto pos = s.find(old);
    require(pos != string::npos, "absent test operand: " + old);
    return s.replace(pos, old.size(), replacement);
}

Matrix matrix(const string& text = sample) {
    Matrix m(paths);
    m.parse("docs/specs/demo.md", text);
    return m;
}

using Edits = std::vector<std::pair<string, string>>;
void shapes() {
    for (const string trigger : {"WHEN input arrives", "WHILE active", "WHERE enabled",
                                 "WHERE enabled, WHILE active, WHEN input arrives", "BEFORE dispatch",
                                 "AFTER parsing", "IF parsing fails, THEN"}) {
        const auto sentence = trigger + (trigger.ends_with("THEN") ? " " : ", ") + "the reader MAY stop.";
        require(grammar(sentence) == "MAY", sentence);
    }
    for (const string modal : {"MUST", "MUST NOT", "SHOULD", "SHOULD NOT", "MAY"})
        require(grammar(change(subject, "MUST", modal)) == modal, modal);
    require(grammar("The reader MUST pass.") == "MUST" &&
                grammar("The reader SHOULD NOT fail.") == "SHOULD NOT", "literal response");
}

void bad_requirements() {
    for (const string id : {"", "DOC-000", "Doc-101", "DOC-10x", "DOC-0000"}) {
        auto invalid = change(change(sample, "DOC-001", id), "| DOC-001", "| " + id);
        rejects([&] { matrix(invalid); });
    }
    for (const auto& [old, next] : Edits{
             {"| DOC-001", "| "}, {"| DOC-001", "| DOC-000"}, {"| DOC-001", "| Doc-101"},
             {"| DOC-001", "| DOC-10x"}, {"DOC-001 |", "ALT-001 |"}, {"## C-", "## "},
             {"**Effects**", "**Failures**"}, {declaration, ""}, {row, ""}, {"`guide.md`", ""},
             {"`case.py`", "`absent`"}, {"`code.py`", "`../code.py`"}, {"TEST", "CHECK"},
             {subject, change(subject, "MUST", "SHALL")}, {subject, change(subject, "MUST", "should")},
             {subject, change(subject, "MUST", "MUST not")}, {acceptance, ""}, {acceptance, "TBD."},
             {acceptance, "____"}, {subject, "WHEN -, the reader MUST reject negatives."},
             {acceptance, "<!-- Evidence -->"}, {acceptance, "[pending]"}, {acceptance, "as expected"},
             {subject, ""}, {subject, "WHEN input arrives, WHEN active, the reader MUST stop."},
             {subject, "The reader MUST parse and SHOULD validate."},
             {subject, "The reader MUST parse and should validate."}, {subject, "IF input fails, the reader MUST stop."},
             {subject, "The reader MUST ."}, {row, row + "\n" + row},
             {"# Controlled", "The reader MAY edit.\n# Controlled"}, {"C-DOC-001", "C-DOC-000"},
             {acceptance, "hidden\u200bword"}, {acceptance, "\xff"}, {acceptance, "fİxme"},
             {acceptance, "fıxme"}, {acceptance, "New symbol \U0001fae9"}}) {
        auto text = change(sample, old, next);
        rejects([&] { matrix(text); });
    }
}

void disguised_obligations() {
    for (const auto& [old, next] : Edits{
             {acceptance, "`N/A`"}, {acceptance, "The reader MUST accept duplicate keys."},
             {"Read the input", "The reader MUST parse"}, {"DOC-001", "DOC-0000"},
             {"## C-", "```md\n## C-"}, {"## C-", "<!--\n## C-"}, {row, "\n" + row}, {row, "    " + row},
             {"`case.py`", "`docs/spec-audit.md`"}, {"`code.py`", "`records/spec-reports/row.json`"}}) {
        Matrix m(paths);
        m.paths.insert({"docs/spec-audit.md", "records/spec-reports/row.json"});
        auto text = change(sample, old, next);
        rejects([&] { m.parse("demo.md", text); });
    }
}

void quoted_keywords_and_case() {
    matrix(change(sample, acceptance, "paß"));
    for (const string word : {"MAY", "SHALL"})
        require(grammar("The reader MUST reject `" + word + "`.") == "MUST", word);
    auto second = change(change(row, "DOC-001", "DOC-002"), subject, "The reader MUST NOT accept `x`.");
    auto m = matrix(change(sample, subject, "The reader MUST accept `X`.") + second);
    require(m.requirements.size() == 2, "code case lost");
}

void cross_document_and_contradiction() {
    for (const auto& [cid, rid, modality] : std::vector<std::tuple<string, string, string>>{
             {"001", "002", "MUST"}, {"002", "001", "MUST"}, {"002", "002", "MUST NOT"}}) {
        auto second = change(change(sample, "C-DOC-001", "C-DOC-" + cid), "| DOC-001", "| DOC-" + rid);
        second = change(second, subject, change(subject, "MUST", modality));
        auto first = matrix();
        rejects([&] { first.parse("another.md", second); });
    }
    auto second = change(change(row, "DOC-001", "DOC-002"), subject, "The reader MUST NOT accept STRASSE.");
    rejects([&] { matrix(change(sample, subject, "The reader MUST accept Straße.") + second); }, "contradicts");
}

void style_only_warns() {
    auto m = matrix(change(sample, "reject duplicate keys.", "parse quickly and reject duplicate keys."));
    require(m.warnings.size() == 2 && matrix().warnings.empty(), "style findings");
}

void trace_and_unexecuted_state() {
    const auto trace = matrix().trace();
    Paths expected = paths, actual;
    expected.insert("docs/specs/demo.md");
    for (const auto& [path, ids] : trace.at("by_path").items()) {
        require(ids == Json::array({"DOC-001"}), "reverse trace");
        actual.insert(path);
    }
    require(expected == actual, "trace paths");
    const auto& entry = trace.at("requirements").at("DOC-001");
    require(entry.at("verification") == "V-DOC-001" && entry.at("verification_state") == "NOT_RUN" &&
                entry.at("implementation") == "UNKNOWN" && entry.at("disposition") == "APPLY" &&
                trace.at("contracts").contains(entry.at("contract").get<string>()), "missing trace defaults");
}

void compare() {
    auto m = matrix();
    const auto lock = m.lock();
    m.compare(decode(lock.dump()));
    // Independent stamps from tools/repo/specs.py at 0f96c2c.
    require(lock.at("contracts").at("C-DOC-001") ==
                "8a692fa8a7661e9597263c62ab30f72c642f526ed22f3c5155a9024a28dded62" &&
                lock.at("requirements").at("DOC-001")[1] ==
                "da9bb479212ba9f6c7042e55ee7b15449e316c4144957cf97db3e364c996c414", "lock mismatch");
    auto utf = matrix(change(sample, acceptance, "Crème brûlée 🧪 / 例.")).lock();
    require(utf.at("requirements").at("DOC-001")[1] ==
                "f512b0b73f36be63f8f2c905b9c65dc0debe7f1addbcf676a90a3f3bf5c8ec59", "UTF-8 lock mismatch");
    auto added = matrix(sample + change(row, "DOC-001", "DOC-002"));
    added.compare(lock, true);
    rejects([&] { added.compare(lock); }, "unregistered DOC-002");
    rejects([&] { m.compare(added.lock(), true); }, "removed DOC-002");
    rejects([&] { matrix(change(sample, subject, change(subject, "MUST", "MAY"))).compare(lock, true); }, "modality");
    rejects([&] { matrix(change(sample, acceptance, "Read the rejection log.")).compare(lock, true); }, "changed");
    rejects([&] { matrix(change(sample, "UTF-8", "UTF-16")).compare(lock, true); }, "changed");
    rejects([&] { m.compare(Json::object()); });
    auto bad = lock;
    bad["contracts"] = Json::object();
    rejects([&] { m.compare(bad); });
    bad = lock;
    bad["requirements"]["DOC-001"] = {"OK", "x"};
    rejects([&] { m.compare(bad); }, "invalid baseline modality");
    bad["requirements"]["DOC-001"] = {"MUST", "x"};
    rejects([&] { m.compare(bad); }, "invalid baseline digest");
    rejects([] { Matrix({}).lock(); });
}

void json() {
    for (const auto& broken : Strings{R"({"status":"PASS","status":"FAIL"})", R"({"r":[{"id":1,"\u0069d":2}]})",
                                      "\xff", "NaN", "Infinity", "{}[]", "0.0", "\xef\xbb\xbf{}",
                                      string("{}\0[]", 5), R"({"a":1e1})", string(600, '[') + string(600, ']')})
        rejects([&] { decode(broken); });
}

void cli_syntax() {
    for (const auto& args : std::vector<Strings>{{}, {"unknown"}, {"trace", "--unknown"},
             {"trace", "check"}, {"compare", "--base"}, {"compare", "--base", "--environment"},
             {"trace", "--evidence", "-x"}, {"trace", "--environment", "-.."},
             {"trace", "--environment", "-1.2.3"}, {"trace", "--environment", "-1."}}) {
        std::ostringstream errors;
        require(run(args, errors) == 2 && errors.str().starts_with("specs: "), "expected CLI syntax error");
    }
    std::ostringstream errors;
    rejects([&] { run({"compare"}, errors); }, "compare requires --base");
    rejects([&] { run({"trace", "--environment", "CPU"}, errors); }, "all four independent pins");
}

void snapshot_scope() {
    Workspace dir;
    fs::create_directories(dir.root / "records");
    Paths tracked = {"records/path-moves.csv", "records/status-history.md"};
    for (const auto& name : tracked) write(dir.root / name, "original");
    const auto stamp = snapshot(dir.root, tracked);
    for (const auto& name : tracked) {
        write(dir.root / name, "modified");
        require(snapshot(dir.root, tracked) != stamp, "missing source identity: " + name);
        write(dir.root / name, "original");
    }
    tracked.insert({"docs/migration/STATUS.md", "records/state.json", "docs/spec-audit.md",
                    "records/spec-reports/any/result.json"});
    require(snapshot(dir.root, tracked) == stamp, "unexpected source identity scope");
}

void links_and_snapshot() {
    Workspace dir;
    Paths docs = {"one.md", "two.md"};
    auto one = dir.root / "one.md", two = dir.root / "two.md";
    write(one, "[go](two.md#read-this)");
    write(two, "# Read this\n");
    const auto stamp = snapshot(dir.root, docs);
    require(links(dir.root, docs).at("one.md") == Paths{"two.md"}, "missing destination");
    fs::permissions(two, fs::perms::owner_exec, fs::perm_options::add);
    require(snapshot(dir.root, docs) != stamp, "executable flag omitted");
    fs::permissions(two, fs::perms::owner_exec, fs::perm_options::remove);
    write(two, "# Changed\n");
    require(snapshot(dir.root, docs) != stamp, "content omitted");
    rejects([&] { links(dir.root, docs); }, "missing anchor");
    write(one, "[bad](gone.md)");
    rejects([&] { links(dir.root, docs); }, "broken destination");
    write(one, "[go](%74wo.md#changed)\n`[bad](gone.md)`\n~~~\n[bad](gone.md)\n~~~");
    require(links(dir.root, docs).at("one.md") == Paths{"two.md"}, "escaped link");
    fs::create_directories(dir.root / "docs/operator");
    Paths pages_docs = {"one.md", "docs/README.md", "docs/specification.md", "docs/operator/README.md"};
    write(dir.root / "docs/README.md", "# Docs\n");
    write(dir.root / "docs/specification.md", "# Specification\n## Rules\n");
    write(dir.root / "docs/operator/README.md", "# Operator\n");
    write(one, "[home](https://limegs.github.io/sprezzatura/)\n"
               "[spec](https://limegs.github.io/sprezzatura/specification/#rules)\n"
               "[ops](https://limegs.github.io/sprezzatura/operator/)\n");
    require(links(dir.root, pages_docs).at("one.md") ==
                Paths{"docs/README.md", "docs/specification.md", "docs/operator/README.md"},
            "GitHub Pages link resolution");
    write(one, "[bad](https://limegs.github.io/sprezzatura/specification/#missing)");
    rejects([&] { links(dir.root, pages_docs); }, "missing anchor");
    write(one, "[bad](https://limegs.github.io/sprezzatura/missing/)");
    rejects([&] { links(dir.root, pages_docs); }, "broken destination");
}

struct Evidence : Workspace {
    fs::path path = root / "result.json";
    Matrix m = matrix();
    Json record = {{"requirement", "DOC-001"}, {"verification", "V-DOC-001"},
                   {"implementation", "IMPLEMENTED"}, {"verification_state", "PASS"},
                   {"disposition", "APPLY"}, {"evidence", "result.json"}};
    Evidence() { result(); }

    void result(const Json& changes = Json::object()) {
        Json data = {{"requirement", "DOC-001"}, {"verification", "V-DOC-001"},
                     {"verification_state", "PASS"}, {"executed", 1}, {"skipped", 0}, {"failed", 0},
                     {"observation", "Repeated key triggered a duplicate error."}, {"check", "case.py"}};
        data.update(identity);
        data.update(changes);
        raw_result(data.dump());
    }
    void raw_result(const string& raw) {
        write(path, raw);
        record["sha256"] = digest(raw);
    }

    Json validate(const Json& changes = Json::object(), const Json& expected = identity) const {
        Json env = identity;
        env["schema"] = "sprezzatura-evidence-1";
        env["records"] = Json::array({record});
        env.update(changes);
        return evidence(env.dump(), root, m, identity, expected);
    }
    void bad(const Json& changes = Json::object()) const {
        auto rec = record;
        rec.update(changes);
        rejects([&] { validate({{"records", Json::array({rec})}}); });
    }
};

void verified_and_failed() {
    Evidence f;
    require(f.validate().at("DOC-001").at("verification_state") == "PASS", "pass lost");
    f.record["verification_state"] = "FAIL";
    f.result({{"failed", 1}, {"verification_state", "FAIL"}});
    auto trace = f.m.trace(f.validate());
    require(trace.at("requirements").at("DOC-001").at("verification_state") == "FAIL", "failure lost");
    f.bad({{"implementation", "NOT_STARTED"}});
    f.result({{"failed", 2}, {"verification_state", "FAIL"}});
    f.bad();
}

void decimal_counts() {
    Evidence f;
    f.result({{"observation", R"(Literal \"executed\":0 and 2.5 are text.)"}});
    const string large = "18446744073709551616";
    const string original = regular(f.root, "result.json");
    auto executed = [&](const string& token) { return change(original, "\"executed\":1", "\"executed\":" + token); };
    f.raw_result(executed(large));
    require(f.validate().at("DOC-001").at("verification_state") == "PASS", "2^64 executed checks");
    f.raw_result(executed(string(4300, '9')));
    f.validate();
    for (const auto& bad : Strings{string(4301, '9'), "-" + large, "0" + large, large + ".0",
                                    large + "e0", "\"" + large + "\"", "true", "1e0", "1.0"}) {
        f.raw_result(executed(bad));
        f.bad();
    }
    f.raw_result(change(executed(large), "\"skipped\":0", "\"skipped\":" + large));
    rejects([&] { f.validate(); }, "incomplete result");
    f.record["verification_state"] = "FAIL";
    const string failed = change(executed(large), "\"PASS\"", "\"FAIL\"");
    f.raw_result(change(failed, "\"failed\":0", "\"failed\":" + large));
    f.validate();
    for (const string excess : {"18446744073709551617", "100000000000000000000"}) {
        f.raw_result(change(failed, "\"failed\":0", "\"failed\":" + excess));
        rejects([&] { f.validate(); }, "incomplete result");
    }
}

void malformed() {
    Evidence f;
    for (const auto& records : std::vector<Json>{Json::array(), Json::object(), Json::array({nullptr}),
                                                Json::array({f.record, f.record}),
                                                Json::array({Json{{"requirement", Json::array()}}})})
        rejects([&] { f.validate({{"records", records}}); });
    for (const auto& [key, _] : f.record.items()) {
        auto rec = f.record;
        rec.erase(key);
        rejects([&] { f.validate({{"records", Json::array({rec})}}); });
    }
    for (const auto& [key, wrong] : std::vector<std::pair<string, Json>>{
             {"verification_state", "SKIPPED"}, {"implementation", "NOT_STARTED"}, {"implementation", "UNKNOWN"},
             {"implementation", "ready"}, {"verification", "V-DOC-002"}, {"requirement", "DOC-002"},
             {"disposition", nullptr}, {"sha256", string(64, '0')}, {"sha256", "wrong"}, {"extra", "x"}})
        f.bad({{key, wrong}});
    rejects([&] { f.validate({{"extra", true}}); });
}

void independent_identity() {
    Evidence f;
    for (const auto& [key, _] : identity.items()) {
        auto wrong = identity;
        wrong[key] = string(64, 'd');
        f.result();
        rejects([&] { f.validate(Json::object(), wrong); });
        rejects([&] { f.validate(wrong); });
        if (key != "environment") rejects([&] { f.validate(wrong, wrong); }, "stale pin");
        f.result(wrong);
        f.bad();
    }
}

void data_stays_inert() {
    Evidence f;
    static bool spawned = false;
    require(pthread_atfork([] { spawned = true; }, nullptr, nullptr) == 0, "cannot monitor fork");
    const auto marker = f.root / "injected";
    auto literal = "Measured output: $(touch " + marker.string() + ")";
    f.result({{"observation", literal}});
    require(f.validate().at("DOC-001").at("verification_state") == "PASS", "literal observation");
    matrix(change(sample, acceptance, literal));
    require(!spawned && !fs::exists(marker), "input command executed");
}

void observations() {
    Evidence f;
    for (const auto& [key, wrong] : std::vector<std::pair<string, Json>>{
             {"requirement", "DOC-002"}, {"verification", "V-DOC-002"}, {"verification_state", "FAIL"},
             {"observation", "ok"}, {"observation", "**PASS**"}, {"observation", "No tests ran."},
             {"observation", "SKIPPED"}, {"observation", "NOT_RUN"}, {"observation", "TODO"},
             {"observation", ""}, {"check", "code.py"}, {"executed", 0}, {"executed", true},
             {"skipped", 1}, {"failed", 1}, {"failed", -1}, {"failed", false}, {"skipped", false},
             {"executed", 1.0}, {"extra", "x"}}) {
        f.result({{key, wrong}});
        f.bad();
    }
    f.result();
    write(f.path, "{}");
    f.bad();
    fs::remove(f.path);
    f.bad();
}

void unsafe_paths() {
    Evidence f;
    for (const auto& name : Json::array({"../result.json", "./result.json", "/result.json", "file://result.json",
                                        "C:\\result.json", "a//result.json", "%2E%2E/result.json", "", nullptr}))
        f.bad({{"evidence", name}});
    fs::create_symlink(f.path, f.root / "link.json");
    f.bad({{"evidence", "link.json"}});
    fs::create_directory_symlink(f.root, f.root / "dir");
    f.bad({{"evidence", "dir/result.json"}});
    fs::create_hard_link(f.path, f.root / "hard.json");
    f.bad({{"evidence", "hard.json"}});
    write(f.root / "index.json", string((1 << 20) + 1, ' '));
    rejects([&] { regular(f.root, "index.json", true); }, "oversized");
}

void dispositions() {
    Evidence f;
    f.m = matrix(sample + change(change(row, "DOC-001", "DOC-002"), "MUST", "SHOULD") + "\n" +
                 change(change(row, "DOC-001", "DOC-003"), "MUST", "MAY"));
    auto skipped = [](string number, string how, string why) -> Json {
        return {{"requirement", "DOC-" + number}, {"verification", "V-DOC-" + number},
                {"implementation", "UNKNOWN"}, {"verification_state", "NOT_RUN"},
                {"disposition", how}, {"reason", why}};
    };
    const string rationale = "Test host unavailable.";
    const string reason = rationale + " Impact: Check remains open.";
    const auto dev = skipped("002", "DEVIATE", reason);
    const auto omit = skipped("003", "OMIT", "Feature disabled for this run.");
    auto check = [&](const std::vector<Json>& records) { return f.validate({{"records", records}}); };
    const auto accepted = check({f.record, dev});
    require(accepted.at("DOC-001").at("disposition") == "APPLY" &&
                accepted.at("DOC-002").at("reason") == reason, "GOV-020: valid impact rejected");
    auto missing_impact = dev;
    missing_impact["reason"] = rationale;
    rejects([&] { check({f.record, missing_impact}); }, "missing rationale or impact");
    require(check({f.record, dev, omit}).size() == 3, "valid deviation and omission");
    for (const string why : {"", "Unavailable"})
        rejects([&] { check({f.record, skipped("002", "DEVIATE", why)}); }, "missing rationale or impact");
    rejects([&] { check({f.record, skipped("002", "DEVIATE", "Rationale Impact: TBD")}); },
            "justification: empty or placeholder value");
    for (const auto& rec : {skipped("003", "DEVIATE", "Feature disabled for this run."),
                            skipped("002", "OMIT", reason)})
        rejects([&] { check({f.record, rec}); }, "invalid omission or deviation");
    rejects([&] { check({omit, dev}); }, "no applicable");
    rejects([&] { check({skipped("001", "OMIT", "Hardware absent.")}); }, "invalid omission");
    rejects([&] { check({skipped("001", "DEVIATE", reason)}); }, "invalid omission");
    require(check({skipped("001", "APPLY", "No run recorded.")}).size() == 1, "valid NOT_RUN");
}
} // namespace

void selftest() {
    const std::pair<const char*, void (*)()> cases[] = {
        {"shapes", shapes}, {"bad_requirements", bad_requirements},
        {"disguised_obligations", disguised_obligations}, {"quoted_keywords_and_case", quoted_keywords_and_case},
        {"cross_document_and_contradiction", cross_document_and_contradiction},
        {"style_only_warns", style_only_warns}, {"trace_and_unexecuted_state", trace_and_unexecuted_state},
        {"compare", compare}, {"json", json}, {"cli_syntax", cli_syntax},
        {"links_and_snapshot", links_and_snapshot}, {"snapshot_scope", snapshot_scope},
        {"verified_and_failed", verified_and_failed}, {"decimal_counts", decimal_counts}, {"malformed", malformed},
        {"independent_identity", independent_identity}, {"data_stays_inert", data_stays_inert},
        {"observations", observations}, {"paths", unsafe_paths}, {"dispositions", dispositions}};
    for (auto [name, test] : cases) {
        std::cerr << "test_" << name << " ... ";
        test();
        std::cerr << "ok\n";
    }
    std::cerr << std::size(cases) << " tests passed\n";
}
} // namespace specs
