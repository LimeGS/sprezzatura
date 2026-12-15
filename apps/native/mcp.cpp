#include "safe_io.hpp"
#include "wf/pipeline.hpp"

#include <algorithm>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>

namespace wf::flow {
namespace {
namespace fs = std::filesystem;
using Error = std::invalid_argument;
using Names = std::set<std::string>;

void require(bool condition, const char* reason) {
    if (!condition) throw Error(reason);
}

// Check lexical containment before touching any file named by the client.
// The root and all its ancestors must remain under trusted, exclusive control.
void check_components(const Path& path) {
    Path current;
    for (const auto& part : path) {
        current /= part;
        require(!fs::is_symlink(fs::symlink_status(current)), "symlink in local path");
    }
}

Path normalize(const Path& path) {
    require(!path.empty() && path.native().find('\0') == std::string::npos &&
            std::find(path.begin(), path.end(), "..") == path.end(), "invalid local path");
    auto result = fs::absolute(path).lexically_normal();
    if (!result.has_filename()) result = result.parent_path();
    return result;
}

class Local {
    Path root_;

    Path inside(const Path& path) const {
        const auto p = normalize(path);
        auto parts = p.lexically_relative(root_);
        require(!parts.empty() && *parts.begin() != "..", "path outside MCP root");
        check_components(p);
        return p;
    }

    void input(const Path& path) const {
        const auto p = inside(path);
        safe_io::walk_confined_tree(root_, p, false, {});
    }

    // read_recipe hashes its sources, so validate *before* calling it.
    // Only local CPU recipes may cross this boundary. No external plugins.
    void preflight(const Json& node, const Path& base) const {
        static const Names sources{
            "ct","mesh","tifxyz","field","mask","target","weights","observed","probability",
            "validity","grad_mag","nx","ny","cos","winding_manifest","prediction_receipt",
            "normal","phase","embedding","feather","prior","phase_weights","fixed","constraints","lower","afv",
            "geometry","qual","support","pairs","fibre_pairs","reference","reference_weight","initial"
        };
        if (node.is_object()) {
            for (const auto& [key, value] : node.object()) {
                if ((key=="phase" || key=="grad_mag" || key=="cos") && value.is_number()) continue;
                if (sources.contains(key) || (key=="presence" && node.has("grad_mag") && !value.is_number())) {
                    const auto& name = (value.is_string() ? value : value.at("path")).str();
                    require(!name.empty(), "missing local input");
                    input(base / name);
                } else if (key == "device") {
                    require(value.str() == "cpu", "MCP requires CPU recipes");
                } else if (key == "cudss" || (key == "flattening" && value.str() == "cuda-slim")) {
                    throw Error("MCP cannot load CUDA libraries");
                } else preflight(value, base);
            }
        } else if (node.is_array()) {
            for (const auto& item : node.array()) preflight(item, base);
        }
    }

    Recipe recipe(const Json& doc, const Path& base) const {
        preflight(doc, base);
        auto result = read_recipe(doc, base);
        for (const auto& item : result.inputs) inside(item.first);
        return result;
    }

public:
    explicit Local(const Path& root) : root_(normalize(root)) {
        require(root_ != root_.root_path(), "select a dedicated MCP root");
        check_components(root_);
        require(fs::is_directory(root_) && fs::canonical(root_) == root_, "invalid MCP root");
        (void)safe_io::open_dir_confined(root_, root_);
    }

    Recipe configuration(const std::string& name) const {
        const auto path = inside(root_ / name);
        return recipe(safe_io::read_confined_json(root_, path), path.parent_path());
    }

    Path output(const std::string& name, bool create) const {
        auto path = inside(root_ / name);
        require(path != root_ && fs::is_directory(path.parent_path()), "invalid output directory");
        (void)safe_io::open_dir_confined(root_, path.parent_path());
        if (!create) {
            input(path);
            const auto run = safe_io::read_confined_json(root_, path / "RUN.json");
            const Path base = run.at("base").str();
            require(base.is_absolute() && inside(base) == base && fs::is_directory(base), "invalid run base");
            (void)safe_io::open_dir_confined(root_, base);
            preflight(run.at("recipe"), base);
        }
        return path;
    }
};

struct Tool {
    std::string name, description;
    bool config = false, output = false, limits = false;

    std::string schema() const {
        std::string fields, required;
        auto add = [&](const std::string& key, bool mandatory, const char* type = R"({"type":"string","minLength":1})") {
            if (!fields.empty()) fields += ',';
            fields += quote_json(key) + ":" + type;
            if (mandatory) {
                if (!required.empty()) required += ',';
                required += quote_json(key);
            }
        };
        if (config) add("config", true);
        if (output) add("output", true);
        if (name == "verify") add("chunk", false, R"({"type":"integer","minimum":1,"maximum":65536})");
        if (limits) {
            add("until", false, R"({"type":"string","enum":["prepare","field","mesh","flatten","render"]})");
            add("iterations", false, R"({"type":"integer","minimum":0})");
        }
        return R"({"name":)" + quote_json(name) + R"(,"description":)" + quote_json(description)
            + R"(,"inputSchema":{"type":"object","properties":{)" + fields + R"(},"required":[)"
            + required + R"(],"additionalProperties":false}})";
    }

    std::string call(const Json& args, const Local& local, const std::string& binary) const {
        RunOptions options;
        options.binary_sha256 = binary;
        std::size_t chunk=0;
        for (const auto& [key, value] : args.object()) {
            if (name == "verify" && key == "chunk") {
                chunk=value.size_value();
                require(chunk>=1 && chunk<=65536,"invalid verification chunk");
            } else if (limits && key == "iterations") options.iterations = value.size_value();
            else if (limits && key == "until" && !value.str().empty()) options.until = value.str();
            else require(((config && key == "config") || (output && key == "output")) &&
                         !value.str().empty(), "invalid tool argument");
        }
        if (output) options.output = local.output(args.at("output").str(), name == "run");
        if (config) {
            const auto r = local.configuration(args.at("config").str());
            return name == "plan" ? plan(r) : run(r, options);
        }
        if (name == "status") return wf::flow::status(options.output);
        if (name == "verify") return verify(options,chunk);
        if (name == "resume") return resume(options);
        return R"({"engine":"C++20","python_required":false,"device":"cpu","binary_sha256":)"
             + quote_json(binary) + "}";
    }
};

auto available_tools() {
    struct List {
        Tool items[6];
    };
    return List{{
        {"doctor", "Report native runtime identity."},
        {"plan", "Read a local recipe and list workflow stages.", true},
        {"run", "Run a local recipe into a new directory.", true, true, true},
        {"resume", "Continue an existing workflow. Session iteration limits are absolute.", false, true, true},
        {"verify", "Check the workflow and numerical results.", false, true},
        {"status", "Read the stage history.", false, true}
    }};
}

std::string list_tools() {
    std::string result;
    for (const auto& tool : available_tools().items) {
        if (!result.empty()) result += ',';
        result += tool.schema();
    }
    return R"({"tools":[)" + result + "]}";
}

std::string envelope(const std::string& id, const std::string& result) {
    return R"({"jsonrpc":"2.0","id":)" + id + "," + result + "}";
}

std::string error(const std::string& id, int code, const std::string& message) {
    return envelope(id, R"("error":{"code":)" + std::to_string(code)
                       + R"(,"message":)" + quote_json(message) + "}");
}

class Server {
    Local local_;
    std::string binary_;
    enum class Phase { start, initialized, ready } phase_ = Phase::start;

    std::string initialize(const Json& params) {
        static const Names versions{"2024-11-05","2025-03-26","2025-06-18","2025-11-25"};
        const auto& requested = params.at("protocolVersion").str();
        const auto version = versions.contains(requested) ? requested : "2025-11-25";
        phase_ = Phase::initialized;
        return R"({"protocolVersion":)" + quote_json(version)
             + R"(,"capabilities":{"tools":{}},"serverInfo":{"name":"sprezzatura","version":"1.0"}})";
    }

    std::string execute(const Json& params) const {
        const auto& name = params.at("name").str();
        const Json empty(Json::Object{});
        const auto& args = params.has("arguments") ? params.at("arguments") : empty;
        require(args.is_object(), "expected tool arguments");
        for (const auto& tool : available_tools().items) if (tool.name == name) {
            std::string text;
            bool failed = false;
            try {
                text = parse_json(tool.call(args, local_, binary_)).dump();
            } catch (const std::exception& e) {
                failed = true;
                text = e.what();
            }
            return R"({"content":[{"type":"text","text":)" + quote_json(text)
                + R"(}],"isError":)" + (failed ? "true" : "false") + "}";
        }
        throw Error("unknown tool");
    }

public:
    Server(const Path& root, const std::string& binary) : local_(root), binary_(binary) {}

    std::string reply(std::string_view line) {
        Json request;
        try { request = parse_json(line); }
        catch (const std::exception&) { return error("null", -32700, "Parse error"); }
        std::string id = "null";
        try {
            if (request.at("jsonrpc").str() != "2.0") throw Error("invalid JSON-RPC version");
            const auto& method = request.at("method").str();
            if (!request.has("id")) {
                if (method == "notifications/initialized" && phase_ == Phase::initialized) phase_ = Phase::ready;
                return {}; // Notifications never execute tools.
            }
            const auto& identifier = request.at("id");
            if (!identifier.is_string()) (void)identifier.integer();
            id = identifier.dump();
            const Json empty(Json::Object{});
            const auto& params = request.has("params") ? request.at("params") : empty;
            require(params.is_object(), "expected params object");
            std::string result;
            if (method == "ping") result = "{}";
            else if (method == "initialize" && phase_ == Phase::start) result = initialize(params);
            else if (phase_ != Phase::ready) return error(id, -32600, "Initialize first");
            else if (method == "tools/list") result = list_tools();
            else if (method == "tools/call") result = execute(params);
            else return error(id, -32601, "Method not found");
            return envelope(id, R"("result":)" + result);
        } catch (const std::exception&) {
            return id == "null" ? error(id, -32600, "Invalid Request") : error(id, -32602, "Invalid params");
        }
    }
};

} // namespace

int workflow_mcp(const std::filesystem::path& sandbox, const std::string& binary_sha256) {
    Server server(sandbox, binary_sha256);
    constexpr std::size_t max_line = 1U << 20;
    std::vector<char> line(max_line + 1);
    for (;;) {
        std::cin.getline(line.data(), static_cast<std::streamsize>(line.size()));
        if (std::cin.bad()) throw std::runtime_error("MCP input failed");
        if (std::cin.eof() && !std::cin.gcount()) break;
        std::string reply;
        if (std::cin.fail()) {
            std::cin.clear();
            std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
            reply = error("null", -32700, "Message too large");
        } else {
            const auto n = static_cast<std::size_t>(std::cin.gcount()) - (std::cin.eof() ? 0 : 1);
            reply = server.reply({line.data(), n});
        }
        if (!reply.empty() && !(std::cout << reply << '\n' << std::flush))
            throw std::runtime_error("MCP output failed");
    }
    return 0;
}
} // namespace wf::flow
