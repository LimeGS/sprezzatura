// C-SRC-001: audit the frozen import and recover the optional historical reference.
#include <nlohmann/json.hpp>
#include <openssl/evp.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
using std::string;
using Strings = std::vector<string>;
using Json = nlohmann::ordered_json;

const string archive = "7f490220a1b0afb495482d8ac4fd537898c063e7";
const string core_archive = "2a158bd47a8ef9ac188b89c1467e47cd8d433306";
fs::path root, tmp;
volatile std::sig_atomic_t interrupted = 0;

void check(bool ok, const string& message) {
    if (!ok) throw std::runtime_error(message);
}

string read_file(const fs::path& path) {
    check(fs::is_regular_file(fs::symlink_status(path)), "missing regular file " + path.string());
    std::ifstream stream(path, std::ios::binary);
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    string data(fs::file_size(path), '\0');
    stream.read(data.data(), data.size());
    check(stream.peek() == EOF, "file changed " + path.string());
    return data;
}

string digest(const string& data, const EVP_MD* type) {
    unsigned char bytes[EVP_MAX_MD_SIZE];
    unsigned size;
    check(EVP_Digest(data.data(), data.size(), bytes, &size, type, nullptr) == 1, "digest failed");
    constexpr char hex[] = "0123456789abcdef";
    string result;
    for (unsigned i = 0; i < size; ++i) {
        result += hex[bytes[i] >> 4];
        result += hex[bytes[i] & 15];
    }
    return result;
}

// Use argument vectors and private files: Git paths and blob streams can contain newlines and NULs.
string run(const Strings& args, const string& input = {}) {
    const auto in = tmp / "stdin", out = tmp / "stdout";
    std::ofstream stream(in, std::ios::binary);
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream.write(input.data(), input.size());
    stream.close();
    std::vector<char*> argv;
    for (const auto& arg : args) {
        check(arg.find('\0') == string::npos, "NUL in argument");
        argv.push_back(const_cast<char*>(arg.c_str()));
    }
    argv.push_back(nullptr);
    pid_t child = fork();
    check(child >= 0, "cannot start " + args.front());
    if (child == 0) {
        if (!freopen(in.c_str(), "rb", stdin) || !freopen(out.c_str(), "wb", stdout)) _exit(126);
        execvp(argv.front(), argv.data());
        _exit(127);
    }
    int status;
    while (waitpid(child, &status, 0) < 0) check(errno == EINTR, "waitpid failed");
    check(!interrupted, "interrupted");
    check(WIFEXITED(status) && WEXITSTATUS(status) == 0, "command failed: " + args.front() + " " + args.back());
    return read_file(out);
}

string git(const fs::path& base, Strings args, const string& input = {}) {
    args.insert(args.begin(), {"git", "-C", base.string(), "-c", "core.hooksPath=/dev/null"});
    return run(args, input);
}

string line(string data) {
    check(data.ends_with('\n'), "missing command output");
    data.pop_back();
    return data;
}

string resolve(const fs::path& base, const string& ref) {
    return line(git(base, {"rev-parse", "--verify", "--end-of-options", ref}));
}

Strings records(const string& data) {
    Strings result;
    for (size_t pos = 0; pos < data.size();) {
        auto end = data.find('\0', pos);
        check(end != string::npos && end > pos, "invalid NUL record");
        result.push_back(data.substr(pos, end - pos));
        pos = end + 1;
    }
    return result;
}

bool safe(const string& name) {
    const fs::path path(name);
    return !name.empty() && !path.is_absolute() && path.lexically_normal().string() == name &&
           std::find(path.begin(), path.end(), "..") == path.end() &&
           std::find(path.begin(), path.end(), ".git") == path.end();
}

struct Entry {
    string name, mode, oid;
    size_t size;
    mode_t permissions() const { return mode == "100755" ? 0755 : 0644; }
};
using Entries = std::vector<Entry>;

Entries rows(const fs::path& base, const string& ref) {
    Entries entries;
    for (const auto& record : records(git(base, {"ls-tree", "-r", "-l", "-z", ref}))) {
        auto tab = record.find('\t');
        check(tab != string::npos, "invalid tree entry");
        std::istringstream meta(record.substr(0, tab));
        Entry e;
        e.name = record.substr(tab + 1);
        string kind, extra;
        check(safe(e.name), "unsafe path " + e.name);
        check(meta >> e.mode >> kind >> e.oid >> e.size && !(meta >> extra) &&
              kind == "blob" && (e.mode == "100644" || e.mode == "100755"),
              "unsupported entry " + e.name);
        entries.push_back(e);
    }
    return entries;
}

void check_blob(const Entry& e, const string& data) {
    check(!data.starts_with("version https://git-lfs.github.com/spec/"), "LFS pointer " + e.name);
    check(data.size() == e.size &&
          digest("blob " + std::to_string(data.size()) + '\0' + data, EVP_sha1()) == e.oid,
          "content " + e.name);
}

void inspect_file(const fs::path& directory, const Entry& e, bool exact) {
    auto path = directory / e.name;
    struct stat info{};
    check(lstat(path.c_str(), &info) == 0 && S_ISREG(info.st_mode), "missing regular file " + path.string());
    bool git_mode = e.mode == "100755" ? (info.st_mode & S_IXUSR) != 0 : (info.st_mode & 0111) == 0;
    check(exact ? (info.st_mode & 07777) == e.permissions() : git_mode, "mode " + path.string());
    check_blob(e, read_file(path));
}

Entries inspect(const fs::path& base, const string& ref, size_t count, const fs::path& disk = {}) {
    auto entries = rows(base, ref);
    check(entries.size() == count, "count " + ref);
    if (!disk.empty()) {
        for (const auto& e : entries) {
            auto p = disk;
            check(!fs::is_symlink(p), "symlink " + p.string());
            for (const auto& part : fs::path(e.name).parent_path()) {
                p /= part;
                check(!fs::is_symlink(p), "symlink " + p.string());
            }
            inspect_file(disk, e, false);
        }
    }
    return entries;
}

string core_tree(const string& revision = "HEAD") {
    string pin = Json::parse(read_file(root / "provenance/import.json")).at("active_trees").at("core");
    string archived;
    try {
        archived = resolve(root, core_archive + ":components/core");
    } catch (const std::runtime_error&) {
        throw std::runtime_error("missing Core archive; use a full Git clone");
    }
    check(archived == pin, "archived Core tree drift");
    auto retained = records(git(root, {"ls-tree", "-r", "-z", pin}));
    std::erase_if(retained, [](const string& entry) { return entry.ends_with(".py"); });
    auto live = resolve(root, revision + ":components/core");
    check(records(git(root, {"ls-tree", "-r", "-z", live})) == retained, "retained Core tree drift");
    return pin;
}

Entries core_files() {
    auto files = rows(root, core_tree());
    for (const auto& e : files) {
        if (e.name.starts_with("src/")) {
            check(e.mode == "100644" && e.name.ends_with(".py") &&
                  e.name.find('/', 4) == string::npos, "invalid Core module " + e.name);
        }
    }
    std::erase_if(files, [](const Entry& e) { return !e.name.ends_with(".py"); });
    return files;
}

void verify_caches(const std::vector<fs::path>& caches) {
    // Recompile without imports. Keep the original filename and timestamp in each code object.
    const auto prefix = tmp / "bytecode";
    const char* python = std::getenv("PYTHON");
    Strings args{python && *python ? python : "python3.12", "-I", "-B", "-X",
                 "pycache_prefix=" + prefix.string(), "-m", "py_compile"};
    std::vector<fs::path> paths;
    for (const auto& cache : caches) {
        for (const auto& item : fs::directory_iterator(cache)) {
            auto path = item.path();
            auto name = path.filename().string();
            auto source = cache.parent_path() / (name.substr(0, name.find('.')) + ".py");
            check(fs::is_regular_file(item.symlink_status()) && fs::is_regular_file(fs::symlink_status(source)),
                  "unexpected Core cache entry " + path.string());
            paths.push_back(path);
            args.push_back(source.string());
        }
    }
    if (paths.empty()) return;
    unsetenv("SOURCE_DATE_EPOCH");
    run(args);
    for (const auto& path : paths) {
        auto fresh = prefix / path.parent_path().parent_path().relative_path() / path.filename();
        check(fs::is_regular_file(fresh) && read_file(path) == read_file(fresh),
              "unverified bytecode " + path.string());
    }
}

bool verify_core(const fs::path& core) {
    check(!fs::is_symlink(core.parent_path()) && !fs::is_symlink(core), "symlinked Core parent");
    if (!fs::exists(core)) return false;
    std::set<string> found;
    std::vector<fs::path> caches;
    const std::set<string> folders{"benchmarks", "examples", "lean-verification", "src", "tests", "tools"};
    for (const auto& item : fs::directory_iterator(core)) {
        auto folder = item.path();
        auto ext = folder.extension();
        check(ext != ".py" && ext != ".pyc" && ext != ".so", "unexpected Core code: " + folder.string());
        if (!folders.contains(folder.filename())) continue;
        check(!item.is_symlink() && item.is_directory(), "symlink or obstructed Core directory: " + folder.string());
        bool src = folder.filename() == "src";
        for (fs::recursive_directory_iterator it(folder), end; it != end; ++it) {
            auto path = it->path();
            check(!it->is_symlink(), "symlink in Core: " + path.string());
            if (it->is_directory() && path.filename() == "__pycache__") {
                caches.push_back(path);
                it.disable_recursion_pending();
            } else if (src && it->is_directory() && path.filename() == "winding_field.egg-info") {
                it.disable_recursion_pending();
            } else if (path.extension() == ".py") {
                check(it->is_regular_file(), "obstructed Core input: " + path.string());
                found.insert(path.lexically_relative(core).string());
            } else {
                check(!src && path.extension() != ".pyc" && path.extension() != ".so",
                      "unexpected Core code: " + path.string());
            }
        }
    }
    if (found.empty()) {
        for (const auto& cache : caches)
            check(fs::is_empty(cache), "remove stale Core cache before restoring: " + cache.string());
        return false;
    }
    for (const auto& e : core_files()) {
        check(found.erase(e.name) == 1, "partial Core reference: " + e.name);
        inspect_file(core, e, true);
    }
    if (!found.empty()) throw std::runtime_error("unexpected Core input: " + *found.begin());
    verify_caches(caches);
    return true;
}

// A local edit can retain both the inode and the size of the file we wrote.
struct Creation {
    struct Item { fs::path path; struct stat info; string bytes{}; };
    std::vector<Item> created;
    ~Creation() {
        for (auto it = created.rbegin(); it != created.rend(); ++it) {
            struct stat current{};
            if (lstat(it->path.c_str(), &current) != 0 || current.st_dev != it->info.st_dev ||
                current.st_ino != it->info.st_ino || current.st_mode != it->info.st_mode) continue;
            if (S_ISREG(current.st_mode)) {
                try {
                    if (current.st_size != static_cast<off_t>(it->bytes.size()) ||
                        read_file(it->path) != it->bytes) continue;
                } catch (const std::exception& error) {
                    std::cerr << "cannot verify rollback of " << it->path << ": " << error.what() << '\n';
                    continue;
                }
            }
            if (std::remove(it->path.c_str()) != 0)
                std::cerr << "cannot roll back " << it->path << '\n';
        }
    }
    void directory(const fs::path& path, bool exclusive = false) {
        if (fs::create_directory(path)) {
            struct stat info{};
            check(lstat(path.c_str(), &info) == 0, "cannot stat " + path.string());
            created.push_back({path, info});
        } else {
            check(!exclusive && !fs::is_symlink(path) && fs::is_directory(path),
                  "obstructed directory " + path.string());
        }
    }
    void file(const fs::path& path, const string& data, mode_t mode) {
        check(!interrupted, "interrupted");
        int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
        check(fd >= 0, "cannot create " + path.string());
        struct stat info{};
        check(fstat(fd, &info) == 0, "cannot stat " + path.string());
        created.push_back({path, info, data});
        auto written = write(fd, data.data(), data.size());
        bool complete = written == static_cast<ssize_t>(data.size());
        if (!complete) created.back().bytes.resize(written < 0 ? 0 : written);
        bool ok = complete && fchmod(fd, mode) == 0;
        if (ok) created.back().info.st_mode = S_IFREG | mode;
        check(close(fd) == 0 && ok, "cannot write " + path.string());
        check(!interrupted, "interrupted");
    }
};

void export_core(const fs::path& core, bool exclusive) {
    if (exclusive) check(!fs::exists(fs::symlink_status(core)), "Core destination exists");
    if (verify_core(core)) return;
    auto files = core_files();
    string input;
    for (const auto& e : files) {
        auto target = core / e.name;
        auto parent = target.parent_path();
        check(!fs::exists(parent) || fs::is_directory(parent), "obstructed Core directory: " + parent.string());
        check(!fs::exists(fs::symlink_status(target)), "obstructed Core input: " + target.string());
        input += e.oid + "\n";
    }
    std::istringstream blobs(git(root, {"cat-file", "--batch"}, input));
    Creation output;
    output.directory(core, exclusive);
    for (const auto& e : files) {
        string header;
        check(std::getline(blobs, header) && header == e.oid + " blob " + std::to_string(e.size),
              "missing blob " + e.name);
        string data(e.size, '\0');
        check(blobs.read(data.data(), data.size()) && blobs.get() == '\n', "truncated blob " + e.name);
        check_blob(e, data);
        fs::path folder = core;
        for (const auto& part : fs::path(e.name).parent_path()) output.directory(folder /= part);
        output.file(core / e.name, data, e.permissions());
    }
    check(blobs.peek() == EOF, "unexpected Core data");
    check(verify_core(core), "missing Core reference");
    output.created.clear();
}

// All pinned pyproject blobs declare a single literal version in the [project] table.
void version(const fs::path& base, const string& tree, const string& expected, const string& name) {
    std::istringstream manifest(git(base, {"show", tree + ":pyproject.toml"}));
    bool project = false, found = false;
    for (string text; std::getline(manifest, text);) {
        if (text.starts_with('[')) project = text == "[project]";
        if (project && text.starts_with("version")) {
            check(!found && text == "version = \"" + expected + "\"", "version " + name);
            found = true;
        }
    }
    check(found, "missing version " + name);
}

string csv_row(const Strings& fields) {
    string row;
    for (const auto& field : fields) {
        if (field.find_first_of(",\"\n") == string::npos) {
            row += field;
        } else {
            row += '"';
            for (char c : field) {
                if (c == '"') row += '"';
                row += c;
            }
            row += '"';
        }
        row += ',';
    }
    row.back() = '\n';
    return row;
}

void integrated(const string& key, const string& prefix, const Json& manifest) {
    auto active = archive + ":" + prefix;
    check(resolve(root, active) == manifest.at("active_trees").at(key).get<string>(), "active tree drift " + key);
    inspect(root, active, manifest.at("active_file_counts").at(key));
    if (key == "cli") {
        check(!fs::exists(fs::symlink_status(root / prefix)) &&
              git(root, {"ls-files", "--", prefix}).empty(), "retired CLI present");
    } else {
        auto live = "HEAD:" + prefix;
        if (key == "core") {
            core_tree();
            verify_core(root / prefix);
        } else {
            auto studio = Json::parse(read_file(root / "provenance/studio.json"));
            check(resolve(root, live) == studio.at("tree").get<string>(), "active tree drift " + key);
        }
        auto count = records(git(root, {"ls-tree", "-r", "-z", live})).size();
        inspect(root, live, count, root / prefix);
    }
    auto delta = records(git(root, {"diff", "--no-ext-diff", "--name-only", "-z",
                                    manifest.at("snapshot_tree"), archive, "--", prefix}));
    check(delta == manifest.at("adaptations").value(key, Strings{}), "unreviewed delta " + key);
    check(git(root, {"status", "--porcelain", "--", prefix}).empty(), "dirty " + prefix);
}

std::pair<string, Json> inventory(const fs::path& external, const Json& frozen, const Json& manifest) {
    string map = "repository,commit,path,mode,type,oid,bytes,owner,destination,action,rationale,test,status\n";
    Json counts = Json::object();
    for (const auto& [key, src] : frozen.items()) {
        string prefix = src.at("prefix"), repo = src.at("repository"), commit = src.at("commit");
        fs::path base = root, disk;
        string ref;
        if (!external.empty()) {
            base = external / fs::path(repo).filename();
            check(line(git(base, {"remote", "get-url", "origin"})) == "https://github.com/" + repo + ".git",
                  "remote " + key);
            if (!prefix.empty()) {
                check(resolve(base, "HEAD") == commit, "source revision " + key);
                check(git(base, {"status", "--porcelain"}).empty(), "dirty " + base.string());
                disk = base;
            }
            ref = commit + "^{tree}";
        } else {
            if (prefix.empty()) continue;
            integrated(key, prefix, manifest);
            ref = manifest.at("snapshot_tree").get<string>() + ":" + prefix;
        }
        auto tree = resolve(base, ref);
        check(tree == src.at("tree").get<string>(), "tree " + key);
        auto entries = inspect(base, tree, src.at("files"), disk);
        counts[key] = entries.size();
        version(base, tree, src.at("version"), key);
        if (key == "cli" || key == "studio_cli") {
            auto pin = Json::parse(git(base, {"show", tree + ":provenance/core.json"}));
            check(pin.at("revision") == frozen.at(key == "cli" ? "cli_core" : "studio_core").at("commit"),
                  "core pin " + key);
        }
        if (!prefix.empty()) {
            for (const auto& e : entries) {
                map += csv_row({repo, commit, e.name, e.mode, "blob", e.oid, std::to_string(e.size),
                                key, prefix + "/" + e.name, "snapshot", "retain upstream bytes and mode",
                                "sources-check", "MAPPED"});
            }
        }
    }
    return {map, counts};
}

void environment(const char* key, const string& value) {
    check(setenv(key, value.c_str(), 1) == 0, "cannot set " + string(key));
}

string cpu_cli_tree(const string& tree) {
    environment("GIT_INDEX_FILE", tmp / "cli-index");
    git(root, {"read-tree", tree});
    auto files = records(git(root, {"ls-files", "-z", "--", "src/winding_field/_native/vc3d"}));
    check(files.size() == 2, "unexpected archived executable inventory");
    git(root, {"update-index", "--force-remove", "--", files[0], files[1]});
    auto result = line(git(root, {"write-tree"}));
    environment("GIT_INDEX_FILE", tmp / "index");
    return result;
}

Json current_trees(const Json& frozen, const Json& manifest) {
    auto active = Json::parse(read_file(root / "provenance/active.lock.json"));
    const auto& current = active.at("sources");
    for (auto name : {"studio", "studio_cli", "studio_core"})
        check(current.at(name) == frozen.at(name), "unexpected B1 change " + string(name));
    for (auto name : {"core", "cli", "cli_core"})
        for (auto field : {"repository", "prefix"})
            check(current.at(name).at(field) == frozen.at(name).at(field), "source drift " + string(name));

    const std::set<string> excluded{
        "components/cli/.mailmap", "components/cli/README.md", "components/cli/docs/DOCKER.md",
        "components/cli/notebooks/scroll_winding_surface_to_spiral.ipynb",
        "components/cli/tests/test_colab_spiral.py", "components/core/.mailmap", "components/core/CHANGELOG.md"};
    const auto& delta = active.at("delta");
    std::set<string> paths;
    for (const auto& entry : delta) {
        string path = entry.at("path");
        check((path.starts_with("components/cli/") || path.starts_with("components/core/")) &&
              safe(path) && paths.insert(path).second, "invalid active source paths");
    }
    check(active.at("upstream_hash_only").get<std::set<string>>() == excluded &&
          std::includes(paths.begin(), paths.end(), excluded.begin(), excluded.end()),
          "unexpected reference exclusion");

    // All reconstructed trees, even the complete CPU probes, stay out of the checkout.
    string snapshot = manifest.at("snapshot_tree");
    auto store = line(git(root, {"rev-parse", "--path-format=absolute", "--git-path", "objects"}));
    fs::create_directory(tmp / "objects");
    environment("GIT_INDEX_FILE", tmp / "index");
    environment("GIT_ALTERNATE_OBJECT_DIRECTORIES", store);
    environment("GIT_OBJECT_DIRECTORY", tmp / "objects");
    git(root, {"read-tree", snapshot});
    std::map<string, Entry> original;
    for (const auto& e : rows(root, snapshot)) original.emplace(e.name, e);
    Strings restore{"restore", "--source=" + archive, "--staged", "--"};
    for (const auto& entry : delta) {
        string path = entry.at("path");
        auto found = original.find(path);
        check(entry.at("before").is_null() ? found == original.end() :
              found != original.end() && found->second.mode == entry.at("mode").get<string>() &&
              found->second.oid == entry.at("before").get<string>(), "historical mismatch " + path);
        if (!excluded.contains(path)) restore.push_back(path);
    }
    git(root, restore);

    // Apply only the upstream substitutions, excluding candidate dependency and build changes.
    auto rebuild = [&](const string& file, const std::vector<std::pair<string, string>>& changes) {
        auto raw = git(root, {"show", snapshot + ":" + file});
        for (const auto& [name, field] : changes) {
            string old = frozen.at(name).at(field);
            auto pos = raw.find(old);
            check(!old.empty() && pos != string::npos && raw.rfind(old) == pos, "unexpected upstream template " + file);
            raw.replace(pos, old.size(), current.at(name).at(field).get<string>());
        }
        auto oid = line(git(root, {"hash-object", "-w", "--stdin"}, raw));
        git(root, {"update-index", "--cacheinfo", "100644", oid, file});
    };
    rebuild("components/core/pyproject.toml", {{"core", "version"}});
    rebuild("components/cli/pyproject.toml", {{"cli", "version"}, {"cli_core", "commit"}});
    rebuild("components/cli/docker/cli.in", {{"cli_core", "commit"}});
    Strings remove{"update-index", "--force-remove", "--"};
    remove.insert(remove.end(), excluded.begin(), excluded.end());
    git(root, remove);
    Json probe, upstream;
    for (string name : {"cli", "core"}) {
        string prefix = current.at(name).at("prefix").get<string>() + "/";
        auto tree = line(git(root, {"write-tree", "--prefix=" + prefix}));
        size_t count = current.at(name).at("files");
        for (const auto& path : excluded) count -= path.starts_with(prefix);
        if (name == "cli") {
            tree = cpu_cli_tree(tree);
            count -= 2;
        }
        inspect(root, tree, count);
        probe[name] = {{"tree", tree}, {"files", count}};
        version(root, tree, current.at(name).at("version"), name);
    }
    auto pin = Json::parse(git(root, {"show", probe.at("cli").at("tree").get<string>() + ":provenance/core.json"}));
    check(pin.at("revision") == current.at("cli_core").at("commit") &&
          pin.at("version") == current.at("cli_core").at("version"), "A1 CLI core revision");
    for (const auto& entry : delta) {
        string path = entry.at("path"), mode = entry.at("mode"), oid = entry.at("after");
        if (excluded.contains(path)) {
            git(root, {"update-index", "--add", "--cacheinfo", mode, oid, path});
        } else {
            check(git(root, {"ls-files", "-s", "-z", "--", path}) == mode + " " + oid + " 0\t" + path + '\0',
                  "upstream file drift " + path);
        }
    }
    for (string name : {"core", "cli", "studio", "cli_core"}) {
        string prefix = current.at(name).at("prefix");
        if (name == "cli_core") {
            git(root, {"update-index", "--force-remove", "--", "components/core/.mailmap"});
            prefix = "components/core";
        }
        auto tree = line(git(root, {"write-tree", "--missing-ok", "--prefix=" + prefix + "/"}));
        check(tree == current.at(name).at("tree").get<string>(), "upstream tree drift " + name);
        check(records(git(root, {"ls-files", "-z", "--", prefix})).size() == current.at(name).at("files"),
              "upstream count " + name);
        upstream[name] = tree;
    }
    return {{"upstream", upstream}, {"probe", probe}};
}

void audit(const fs::path& external, bool create) {
    auto frozen = Json::parse(read_file(root / "provenance/sources.lock.json")).at("sources");
    auto manifest = Json::parse(read_file(root / "provenance/import.json"));
    auto [content, counts] = inventory(external, frozen, manifest);
    auto map = root / "records/inventory/files.csv";
    Creation output;
    if (create) output.file(map, content, 0644);
    check(read_file(map) == content, "migration map mismatch");
    Json report{{"status", "PASS"}, {"scope", external.empty() ? "snapshot" : "origins"},
                {"files", counts}, {"historical_sources", external.empty() ? current_trees(frozen, manifest) : Json(nullptr)},
                {"sha256", digest(content, EVP_sha256())}};
    std::cout << report.dump() << '\n';
    output.created.clear();
}

constexpr auto usage =
    "Usage: bash tools/repo/sources.sh [--sources DIR [--create-map] | --prepare-core | --check-core |\n"
    "       --core-tree [REV] | --core-files | --export-core NEW_PATH | --verify-core PATH]\n";
} // namespace

int main(int argc, char** argv) try {
    if (argc < 3) throw std::runtime_error(usage);
    for (int signal : {SIGINT, SIGTERM}) std::signal(signal, [](int) { interrupted = 1; });
    root = argv[1];
    tmp = argv[2];
    Strings args(argv + 3, argv + argc);
    auto core = root / "components/core";
    if (args.empty()) {
        audit({}, false);
    } else if (args == Strings{"--help"} || args == Strings{"-h"}) {
        std::cout << usage;
    } else if (args == Strings{"--prepare-core"}) {
        export_core(core, false);
    } else if (args == Strings{"--check-core"}) {
        check(verify_core(core), "missing Core reference");
    } else if (args == Strings{"--core-files"}) {
        for (const auto& e : core_files()) std::cout << e.name << '\n';
    } else if (args[0] == "--core-tree" && (args.size() == 1 ||
               (args.size() == 2 && !args[1].empty() && !args[1].starts_with('-')))) {
        std::cout << core_tree(args.size() == 1 ? "HEAD" : args[1]) << '\n';
    } else {
        bool create = args.front() == "--create-map" || args.back() == "--create-map";
        if (create) args.erase(args.front() == "--create-map" ? args.begin() : args.end() - 1);
        if (args.size() == 1 && args[0].starts_with("--sources=")) args = {"--sources", args[0].substr(10)};
        if (args.size() != 2 || args[1].empty() || args[1].starts_with("--") ||
            (create && args[0] != "--sources")) {
            if (create) std::cerr << "--create-map requires --sources\n";
            std::cerr << usage;
            return 2;
        }
        auto path = fs::absolute(args[1]);
        if (args[0] == "--export-core" || args[0] == "--verify-core") {
            fs::path parent;
            for (const auto& part : path) {
                parent /= part;
                check(!fs::is_symlink(parent), "symlink in Core path: " + parent.string());
            }
            path = path.lexically_normal();
            if (!path.has_filename()) path = path.parent_path();
        }
        if (args[0] == "--sources") audit(path, create);
        else if (args[0] == "--export-core") export_core(path, true);
        else if (args[0] == "--verify-core") check(verify_core(path), "missing Core reference");
        else {
            std::cerr << usage;
            return 2;
        }
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << "sources: " << error.what() << '\n';
    return 1;
}
