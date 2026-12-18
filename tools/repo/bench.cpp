// Stage throughput and whole-scroll estimates from native receipts.
#include "stages.hpp"
#include "wf/arrays.hpp"

using namespace bench;

namespace {
Strings split(const std::string& text, char separator) {
    Strings result;
    std::istringstream input(text);
    for (std::string s; std::getline(input, s, separator);)
        if (!s.empty()) result.push_back(s);
    return result;
}

std::string trim(const std::string& text) {
    const auto start = text.find_first_not_of(" \r\n\t");
    return start == text.npos ? "" : text.substr(start, text.find_last_not_of(" \r\n\t") - start + 1);
}

std::string text(const Strings& cmd, const Path& root) {
    auto output = root / ".probe", errors = root / ".errors";
    File out(output), err(errors);
    auto p = execute(cmd, ".", out.fd, err.fd, 20);
    auto data = p.expired ? "" : trim(read(output));
    fs::remove(output);
    fs::remove(errors);
    return data;
}

Json machine(const Path& root) {
    auto info = system_info();
    Json result{{"hostname", info.nodename}, {"kernel", info.release}, {"threads", sysconf(_SC_NPROCESSORS_ONLN)},
                {"cpu", info.machine}, {"gpus", Json::array()}};
    for (auto& line : split(text({"lscpu"}, root), '\n'))
        if (line.starts_with("Model name:")) result["cpu"] = trim(line.substr(line.find(':') + 1));
    std::string key;
    double kib;
    if (std::ifstream("/proc/meminfo") >> key >> kib) result["ram_gib"] = rounded(kib / (1 << 20), 1);
    auto gpus = text({"nvidia-smi", "--query-gpu=name,memory.total,driver_version,pcie.link.gen.current,pcie.link.width.current",
                      "--format=csv,noheader"}, root);
    for (auto& line : split(gpus, '\n')) result["gpus"].push_back(trim(line));
    return result;
}

std::pair<double, Json> launch(const Strings& cmd, const Path& log) {
    auto output = log.parent_path() / ".stdout";
    File out(output), err(log);
    auto p = execute(cmd, ".", out.fd, err.fd);
    auto data = trim(read(output));
    fs::remove(output);
    if (p.code) {
        auto errors = read(log);
        constexpr std::string_view prefix = "sprezzatura: failure error: field failed convergence or independent verification: ";
        if (cmd[1] == "field" && p.code == 1 && data.empty() && errors.starts_with(prefix)) {
            auto receipt = Json::parse(errors.substr(prefix.size()));
            require(receipt.at("reason") == "iteration_limit", "field verification failed");
            return {p.ns * 1e-9, {{"status", "BUDGET"}, {"result", receipt}}};
        }
        throw std::runtime_error(cmd[0] + " " + cmd[1] + " exited " + std::to_string(p.code) + ": " +
                                 errors.substr(errors.size() > 2000 ? errors.size() - 2000 : 0));
    }
    auto value = Json::parse(data.substr(data.rfind('\n') + 1), nullptr, false);
    if (cmd[1] == "field")
        require(value.at("status") == "COMPLETE" || value.at("status") == "PAUSED", "unexpected field status");
    return {p.ns * 1e-9, value.is_discarded() ? Json(nullptr) : value};
}

Shape shape_of(const Path& source) {
    auto dims = wf::flow::array_shape(source);
    require(dims.size() == 3 && std::ranges::all_of(dims, [](size_t n) { return n && n <= INT_MAX; }),
            "expected a three-dimensional scan");
    return {int64_t(dims[0]), int64_t(dims[1]), int64_t(dims[2])};
}

int64_t windows(Shape shape, int64_t stride, int64_t overlap = 0) {
    require(stride > 0, "invalid stride");
    int64_t result = 1;
    for (auto n : shape) {
        require(n > 0 && n <= INT_MAX, "invalid scan axis");
        auto count = std::max<int64_t>(1, (n - overlap + stride - 1) / stride);
        require(result <= INT64_MAX / count, "window count overflow");
        result *= count;
    }
    return result;
}

Json occupancy(const Json& options, Shape full) {
    if (!options.at("occupied").is_null()) return band(options.at("occupied"));
    if (options.at("air_level").is_null() || !full[0]) return band();
    try {
        auto level = options.at("air_level").get<Path>();
        auto shape = shape_of(level);
        auto box = std::max<int64_t>(1, std::nearbyint(96 / (double(full[0]) / shape[0])));
        int air = options.at("air");
        wf::flow::ArrayReader low(level);
        std::vector<bool> occupied(windows(shape, box));
        auto ny = (shape[1] + box - 1) / box, nx = (shape[2] + box - 1) / box;
        // Bound decoded memory even when a whole pyramid level exceeds the resident limit.
        auto depth = std::max<int64_t>(1, (1 << 22) / (shape[1] * shape[2]));
        for (int64_t z0 = 0; z0 < shape[0]; z0 += depth) {
            auto z1 = std::min(shape[0], z0 + depth);
            auto slab = low.crop(wf::flow::Shape{size_t(z0), 0, 0},
                                 wf::flow::Shape{size_t(z1), size_t(shape[1]), size_t(shape[2])});
            size_t index = 0;
            for (int64_t z = z0; z < z1; ++z)
                for (int64_t y = 0; y < shape[1]; ++y)
                    for (int64_t x = 0; x < shape[2]; ++x)
                        if (slab.data[index++] > air) occupied[(z / box * ny + y / box) * nx + x / box] = true;
        }
        return band(double(std::count(occupied.begin(), occupied.end(), true)) / occupied.size(), "--air-level");
    } catch (const std::exception& error) {
        std::cerr << "bench: cannot read the air level (" << error.what() << "); using measured shares\n";
        return band();
    }
}

Json infer(const Json& a, const Path& work, Shape shape, Shape full, const Json& fraction, bool fibres) {
    mkdir_new(work);
    int n = a.at("winding_windows");
    auto [lo, hi] = crop(shape, fibres ? a.at("fibres_crop").get<int64_t>() : 64 + 128LL * n, a.at("at"));
    auto ct = fs::canonical(a.at("ct").get<Path>());
    auto output = work / (fibres ? "run" : "plan");
    Json config{{"batch", a.at("batch")}};
    if (fibres) {
        config["schema"] = "sprezzatura-fibres-v1";
        config["ct"] = {{"path", ct}, {"lo", lo}, {"hi", hi}};
        config["spacing_xyz"] = std::vector<double>(3, a.at("spacing_um"));
        config["precision"] = a.at("precision");
        config["air"] = a.at("air");
    } else {
        auto plan = output / "winding-surface";
        fs::create_directories(plan);
        auto items = Json::array();
        for (int z = 0; z < n; ++z)
            for (int y = 0; y < n; ++y)
                for (int x = 0; x < n; ++x) {
                    std::ostringstream id;
                    id << 'w' << std::setfill('0') << std::setw(4) << z << '_' << std::setw(4) << y << '_' << std::setw(4) << x;
                    items.push_back({{"id", id.str()}, {"lo_zyx", {lo[0] + 128LL*z, lo[1] + 128LL*y, lo[2] + 128LL*x}},
                                     {"shape_zyx", {192, 192, 192}}});
                }
        Json doc{{"schema", "winding-surface-scroll-v1"}, {"recipe", "atlas-winding-scroll-reduced-v1"},
                 {"ratio", a.at("winding_ratio")}, {"voxel_spacing_um", a.at("spacing_um")},
                 {"origin_xyz", {0., 0., 0.}}, {"frame", "bench"}, {"invalid_value", nullptr},
                 {"air_max", a.at("air") == 0 ? Json(nullptr) : a.at("air")}, {"batch", a.at("batch")},
                 {"compile", false}, {"windows", std::move(items)}};
        write_new(plan / "PLAN.json", doc.dump() + "\n");
        config["schema"] = "sprezzatura-winding-v1";
        config["ct"] = ct;
    }
    write_new(work / "config.json", config.dump(1) + "\n");
    std::string stage = fibres ? "fibres" : "winding";
    auto [wall, r] = launch({a.at("exe"), stage, "--config", work / "config.json", "--provider", a.at("provider"),
                             "--checkpoint", a.at(stage + "_checkpoint"), "--device", a.at("device"),
                             "--output", output}, work / "log.txt");
    if (fibres) r = load(output / "fibres.json");
    const auto& t = r.at("timing");
    Json row{{"crop_lo_zyx", lo}, {"crop_hi_zyx", hi}, {"process_wall_seconds", rounded(wall, 2)},
             {"read_seconds", t.at("read_seconds")}};
    if (fibres) {
        const auto& w = r.at("windows");
        double steady = t.at("wall_seconds");
        double rate = steady > 0 ? w.at("predicted").get<double>() / steady : 0;
        auto count = windows(full, 96);
        double trace = t.at("trace_thread_seconds").get<double>() / std::max(1, r.at("trace_blocks").get<int>());
        int tracers = r.at("tracers");
        require(tracers > 0, "invalid tracer count");
        auto blocks = windows(full, 2LL * r.at("trace_block").get<int>());
        for (auto key : {"model_load_seconds", "trace_blocks", "tracers", "peak_resident_bytes"}) row[key] = r.at(key);
        for (auto key : {"worker_seconds", "trace_thread_seconds"}) row[key] = t.at(key);
        row["measured_seconds"] = steady;
        row["windows_crop"] = std::max(1, w.at("total").get<int>());
        row["windows_predicted"] = w.at("predicted");
        row["windows_per_second"] = rounded(rate, 3);
        row["trace_seconds_per_block_thread"] = rounded(trace, 3);
        row["scroll_windows"] = banded(count, fraction);
        row["scroll_seconds_stream"] = rate ? banded(count / rate, fraction) : Json(nullptr);
        row["scroll_seconds_trace_floor"] = banded(blocks * trace / tracers, fraction);
        row["receipt"] = output / "fibres.json";
    } else {
        double steady = t.at("inference_seconds").get<double>() - t.at("model_load_seconds").get<double>();
        auto inferred = r.at("windows_inferred").get<int64_t>();
        double rate = steady > 0 ? (inferred - r.at("air_windows").get<int64_t>()) / steady : 0;
        auto count = windows(full, 128, 64);
        uintmax_t bytes = 0;
        for (auto& item : fs::recursive_directory_iterator(output))
            if (item.path().extension() == ".npz") bytes += item.file_size();
        for (auto key : {"model_load_seconds", "write_seconds", "sync_seconds"}) row[key] = t.at(key);
        row["measured_seconds"] = rounded(steady, 3);
        row["windows_inferred"] = inferred;
        row["air_windows"] = r.at("air_windows");
        row["windows_per_second"] = rounded(rate, 3);
        row["archive_bytes_per_window"] = bytes / std::max<int64_t>(1, inferred);
        row["scroll_windows"] = banded(count, fraction);
        row["scroll_seconds"] = rate ? banded(count / rate, fraction) : Json(nullptr);
        if (!a.at("keep").get<bool>()) fs::remove_all(output / "winding-surface/tiles");
    }
    return row;
}

Json coarse(const Json& a, const Path& work, Shape full) {
    mkdir_new(work);
    bool real = a.at("mode") == "real";
    Path config = work / "recipe.json";
    Json recipe;
    double scroll_nodes = 1;
    if (real) {
        auto source = fs::canonical(a.at("coarse_recipe").get<Path>());
        mkdir_new(work / "recipe");
        for (auto& item : fs::directory_iterator(source.parent_path()))
            if (item.path() != source) fs::create_symlink(item.path(), work / "recipe" / item.path().filename());
        config = work / "recipe" / source.filename();
        recipe = load(source);
    } else {
        int n = a.at("coarse_nodes");
        synthetic(work / "ct.npy", n, false);
        recipe = {{"schema", "sprezzatura-native-v1"}, {"frame", "synthetic/planar"},
                  {"calibration", "Two bright and two dark samples per period"}, {"sheet_step", 1},
                  {"grid", {{"shape_zyx", {n, n, n}}, {"spacing_xyz", {1., 1., 1.}}}}, {"ct", "ct.npy"},
                  {"solver", {{"mode", "resident"}, {"device", a.at("coarse_device")}, {"dtype", a.at("coarse_dtype")}}}};
        for (auto d : full) scroll_nodes *= d * a.at("spacing_um").get<double>() / a.at("coarse_um").get<double>();
    }
    auto& solver = recipe["solver"];
    solver["maxiter"] = a.at("coarse_iterations");
    require(solver.value("method", "pcg") == "pcg" && solver.value("block_size", Json(0)) == 0,
            "coarse rates require PCG iterations");
    const auto mode = solver.value("mode", "resident");
    if (mode != "session") solver["rtol"] = 1e-30;
    if (a.at("coarse_device_set") == true) solver["device"] = a.at("coarse_device");
    write_new(config, recipe.dump(1) + "\n");
    auto nodes = windows(recipe.at("grid").at("shape_zyx").get<Shape>(), 1);
    if (real) scroll_nodes = nodes;
    auto [wall, result] = launch({a.at("exe"), "field", "--config", config, "--output", work / "f"},
                                 work / "field.log");
    const auto& receipt = result.at("result");
    require(receipt.at("method") == "pcg" && receipt.at("mode") == mode &&
            receipt.at("device") == solver.value("device", "cpu") &&
            receipt.at("dtype") == solver.value("dtype", "float64"), "field solver identity mismatch");
    const auto& count = receipt.at("iterations");
    require(count.is_number_integer() && count > 0 && count <= solver.at("maxiter") &&
            receipt.at("max_anchor_error") == 0, "invalid field iteration count or anchor");
    int iterations = count;
    bool paused = result.at("status") == "PAUSED" && result.at("reason") == "iteration_limit";
    bool exhausted = result.at("status") == "BUDGET";
    if (paused || exhausted) {
        require(mode == (paused ? "session" : "resident") &&
                count == solver.at("maxiter") && receipt.at("converged") == false &&
                (!paused || hex_digest(receipt.at("generation_sha256"))) &&
                (!exhausted || receipt.at("verification_rtol") == solver.at("rtol")), "unexpected field stop");
        double scale = receipt.at("scale"), rtol = receipt.at("verification_rtol");
        require(scale > 0 && rtol > 0 && receipt.at("residual").get<double>() > scale * rtol,
                "inconsistent budget exhaustion");
    } else {
        require((result.at("status") == "COMPLETE" ||
                 (result.at("status") == "PAUSED" && result.at("reason") == "stage_limit")) &&
                result.at("last_stage") == "field" && receipt.at("converged") == true,
                "field stage failed");
    }
    auto stages = stage_seconds(work / "f.events.jsonl", paused ? "paused" : exhausted ? "failed" : "ok");
    require(stages.at("field").get<double>() > 0, "missing field duration");
    double prep = stages.value("prepare", 0.), field = stages.at("field"), per = field / iterations;
    Json row{{"input", real ? "real recipe" : "synthetic planar grid without fibre rows"}, {"nodes", nodes},
             {"device", receipt.at("device")}, {"dtype", receipt.at("dtype")},
             {"process_wall_seconds", rounded(wall, 2)}, {"prepare_seconds", rounded(prep, 3)},
             {"solve_seconds", rounded(field, 3)}, {"iterations", iterations},
             {"seconds_per_iteration", per ? Json(rounded(per, 5)) : Json(nullptr)},
             {"node_iterations_per_second", per ? Json(std::nearbyint(nodes / per)) : Json(nullptr)},
             {"prepare_nodes_per_second", prep ? Json(std::nearbyint(nodes / prep)) : Json(nullptr)},
             {"note", paused || exhausted ? "iteration budget exhausted" : "converged"}};
    if (scroll_nodes && per) {
        row["scroll_nodes"] = std::nearbyint(scroll_nodes);
        row["scroll_seconds_prepare"] = rounded(prep * scroll_nodes / nodes, 1);
        row["scroll_seconds_solve"] = rounded(scroll_nodes * a.at("scroll_iterations").get<int>() * per / nodes, 1);
        row["scroll_iterations_assumed"] = a.at("scroll_iterations");
    }
    if (!a.at("keep").get<bool>())
        for (auto name : {"f", "ct.npy", "recipe"}) fs::remove_all(work / name);
    return row;
}

std::string default_exe() {
    if (auto path = getenv("PATH"))
        for (auto& dir : split(path, ':')) {
            auto file = Path(dir) / "sprezzatura";
            if (fs::is_regular_file(file) && !access(file.c_str(), X_OK)) return file.string();
        }
    return "build/cpp/sprezzatura";
}
} // namespace

int main(int argc, char** argv) try {
    Json a{{"exe", default_exe()}, {"mode", "synthetic"}, {"stages", "fibres,winding,coarse"},
           {"scroll_shape", "12750,9376,9376"}, {"coarse_recipe", nullptr}, {"ct", nullptr}, {"air_level", nullptr},
           {"occupied", nullptr}, {"spacing_um", 7.91}, {"at", nullptr}, {"air", 0}, {"provider", nullptr},
           {"device", "cuda:0"}, {"batch", 4}, {"precision", "bf16"}, {"fibres_checkpoint", nullptr},
           {"fibres_crop", 1024}, {"winding_checkpoint", nullptr}, {"winding_windows", 4}, {"winding_ratio", 4},
           {"coarse_nodes", 256}, {"coarse_iterations", 500}, {"coarse_device", nullptr}, {"coarse_dtype", "float32"},
           {"coarse_um", 138.24}, {"scroll_iterations", 5000}, {"keep", false}};
    Path root;
    for (int i = 1; i < argc; ++i) {
        std::string flag = argv[i];
        if (flag == "--help" || flag == "-h") {
            std::cout << "bench --output NEW_DIRECTORY [options]\n";
            for (const auto& [key, value] : a.items()) {
                auto name = key;
                std::replace(name.begin(), name.end(), '_', '-');
                std::cout << "  --" << name << " (default " << value << ")\n";
            }
            return 0;
        }
        if (flag == "--keep") {
            a["keep"] = true;
            continue;
        }
        require(flag.starts_with("--") && ++i < argc, "invalid option: " + flag);
        auto key = flag.substr(2);
        std::replace(key.begin(), key.end(), '-', '_');
        if (key == "output") root = argv[i];
        else if (a.at(key).is_number_integer()) {
            auto value = Json::parse(argv[i]);
            require(value.is_number_integer() && value >= (key == "air" ? INT_MIN : 1) && value <= INT_MAX,
                    "invalid " + flag);
            a[key] = value;
        } else if (a.at(key).is_number_float() || key == "occupied") {
            size_t used;
            double value = std::stod(argv[i], &used);
            require(used == std::string_view(argv[i]).size() && std::isfinite(value) &&
                    (key == "occupied" ? value >= 0 && value <= 1 : value > 0), "invalid " + flag);
            a[key] = value;
        } else a[key] = argv[i];
    }
    bool real = a["mode"] == "real", inference = false;
    require(!root.empty() && (real || a["mode"] == "synthetic"), "expected --output and valid --mode");
    require(a["precision"] == "bf16" || a["precision"] == "fp32", "invalid --precision");
    require(a["coarse_dtype"] == "float32" || a["coarse_dtype"] == "float64", "invalid --coarse-dtype");
    a["coarse_device_set"] = !a["coarse_device"].is_null();
    if (a["coarse_device"].is_null()) a["coarse_device"] = "cuda:0";
    a["exe"] = fs::weakly_canonical(fs::absolute(a["exe"].get<Path>()));
    auto stages = split(a["stages"], ',');
    for (auto& name : stages) {
        if (name == "coarse") require(!real || !a["coarse_recipe"].is_null(), "real coarse needs --coarse-recipe");
        else {
            require(name == "fibres" || name == "winding", "unknown stage " + name);
            require(!a["provider"].is_null() && !a[name + "_checkpoint"].is_null() && (!real || !a["ct"].is_null()),
                    name + " needs a provider, a checkpoint and a scan in real mode");
            inference = true;
        }
    }
    require(real || (a["ct"].is_null() && a["coarse_recipe"].is_null() && a["air_level"].is_null()),
            "--ct, --coarse-recipe and --air-level need --mode real");
    require(fs::create_directories(root), "output already exists");
    if (!real && inference) {
        auto side = std::max<int64_t>(a["fibres_crop"].get<int>(), 64 + 128LL * a["winding_windows"].get<int>());
        require(side <= INT_MAX, "invalid spiral size");
        a["ct"] = root / "synthetic-ct.npy";
        synthetic(a["ct"].get<Path>(), side, true);
    }
    auto shape = a["ct"].is_null() ? Shape{} : shape_of(a["ct"].get<Path>());
    auto full = real ? shape : triplet(a["scroll_shape"]);
    auto fraction = occupancy(a, full);
    std::time_t now = std::time(nullptr);
    std::ostringstream started;
    started << std::put_time(std::gmtime(&now), "%FT%TZ");
    Json report{{"schema", "sprezzatura-bench-v1"}, {"started", started.str()}, {"host", machine(root)},
                {"binary", a["exe"]}, {"binary_revision", text({a["exe"], "doctor"}, root).substr(0, 400)},
                {"mode", a["mode"]}, {"options", a}, {"stages", Json::object()},
                {"scan", {{"ct", a["ct"]}, {"shape_zyx", shape[0] ? Json(shape) : Json(nullptr)},
                          {"scroll_shape_zyx", full[0] ? Json(full) : Json(nullptr)},
                          {"spacing_um", a["spacing_um"]}, {"occupied", fraction}}}};
    auto save = [&] {
        std::ofstream output;
        output.exceptions(std::ios::badbit | std::ios::failbit);
        output.open(root / "bench.json");
        output << report.dump(1, ' ', false, Json::error_handler_t::replace) << '\n';
        output.close();
    };
    auto start = Clock::now();
    bool failed = false;
    for (auto& stage : stages) {
        std::cerr << "bench: " << stage << '\n';
        try {
            report["stages"][stage] = stage == "coarse" ? coarse(a, root / stage, full) :
                                      infer(a, root / stage, shape, full, fraction, stage == "fibres");
        } catch (const std::exception& e) {
            report["stages"][stage] = {{"error", e.what()}};
            failed = true;
        }
        save();
    }
    report["total_seconds"] = rounded(elapsed(start) * 1e-9, 1);
    if (!real && a["keep"] == false && inference) fs::remove(a["ct"].get<Path>());
    save();
    auto& host = report["host"];
    Json summary{{"host", host["gpus"].empty() ? host["cpu"] : host["gpus"]}, {"total_seconds", report["total_seconds"]}};
    const std::map<std::string, Strings> keys{
        {"fibres", {"windows_per_second", "scroll_seconds_stream", "scroll_seconds_trace_floor"}},
        {"winding", {"windows_per_second", "scroll_seconds"}},
        {"coarse", {"node_iterations_per_second", "scroll_seconds_prepare", "scroll_seconds_solve"}}};
    for (auto& [name, stage] : report["stages"].items()) {
        if (stage.contains("error")) summary[name] = stage;
        else for (auto& key : keys.at(name)) summary[name][key] = stage[key];
    }
    std::cout << summary.dump(1, ' ', false, Json::error_handler_t::replace) << '\n';
    return failed ? 1 : 0;
} catch (const std::exception& e) {
    return fail(e);
}
