#include "../../tools/qualification/sheet_replay.hpp"
#include <iostream>

namespace {
using namespace replay;

void write(const fs::path& path, const string& data) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    require(bool(out << data), "cannot create fixture");
}

void sql(const fs::path& dir, const string& command) {
    sqlite3* handle = nullptr;
    int status = sqlite3_open((dir / "work.sqlite").c_str(), &handle);
    std::unique_ptr<sqlite3, decltype(&sqlite3_close)> db(handle, sqlite3_close);
    require(status == SQLITE_OK && sqlite3_exec(handle, command.c_str(), nullptr, nullptr, nullptr) == SQLITE_OK,
            "fixture journal failure");
}

const string prefix = "component-000000000001";
const string tile = prefix + "/tiles/000000000-000000000.npz";
const string pin = "1d5a3cffcc3bd5ca93f988a71e8206fc52f1fcc0d30d3fdf183ae66f3bc214f5";

void create(const fs::path& root) {
    const auto dir = root / "level-0000";
    // Preserve identity bytes and the independent digest from the original replay test.
    write(root / "EXPORT.json", R"({"schema": "export-sheets-native-v1", "route": "native-sheet", "implementation_sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"})");
    write(dir / "IDENTITY.json", R"({"implementation_sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc", "pitch_um": 1, "settings": {"flattening_scope": "sheet", "export_tifxyz": true, "parameterizer": {"solver": "cuda-slim", "backend": "cuda-resident", "recipe": "cuda-resident-fp64-v1", "precision": "float64", "gpu": "test", "cudss": "test", "source_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}}, "mesh": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", "ct": {"source": "test"}})");
    Json files;
    for (const auto* name : {"x.tif", "y.tif", "z.tif", "meta.json"}) {
        const auto path = dir / prefix / "tifxyz" / name;
        write(path, "payload");
        files[name] = {{"bytes", 7}, {"sha256", sha(path)}};
    }
    for (const string& name : std::vector<string>{tile, "charts/chart-000000000001.npz", "CT-SNAPSHOT.sqlite",
            prefix + "/overview.png", prefix + "/sheet.png", prefix + "/mask.png"})
        write(dir / name, "fixture");
    auto level = Json::parse(R"({
        "status":"COMPLETE","usable_render":true,"source_mesh_complete":true,
        "requested_tifxyz_complete":true,"target_met":true,"mapped_faces":2,
        "source_faces":2,"coverage_fraction":1,
        "sheet_flatten":{"fallback":[],"pieces":[{"faces":2,"aside_faces":0}]},
        "components":[{"path":"component-000000000001","counts":{"observed_ct":2},
            "grid":{"shape_yx":[2,2],"tile_pixels":256},
            "tifxyz":{"status":"WRITTEN","partial_geometry":false,"surface_cells":1,
                      "path":"component-000000000001/tifxyz"}}]})");
    level["components"][0]["tifxyz"]["manifest"]["files"] = files;
    write(dir / "LEVEL.json", level.dump());
    level["level_value"] = 0;
    const Json sheets = {{"schema","export-sheets-native-v1"}, {"route","native-sheet"},
        {"status","SHEETS_READY"}, {"pitch_um",1}, {"identity_sha256",sha(root / "EXPORT.json")},
        {"levels", {{"level-0000",level}}}, {"level_receipts", {{"level-0000",sha(dir / "LEVEL.json")}}}};
    write(root / "SHEETS.json", sheets.dump());
    string create = "CREATE TABLE files(name TEXT PRIMARY KEY,sha TEXT,bytes INTEGER);";
    for (auto& f : fs::recursive_directory_iterator(dir)) {
        if (!f.is_regular_file() || f.path().filename() == "IDENTITY.json") continue;
        create += "INSERT INTO files VALUES ('" + fs::relative(f.path(), dir).string() + "','" +
                  sha(f.path()) + "'," + std::to_string(f.file_size()) + ");";
    }
    sql(dir, create);
}

void rejected(const string& reason, auto run) {
    try {
        run();
    } catch (const std::exception& error) {
        if (string(error.what()).find(reason) != string::npos) return;
        throw;
    }
    throw std::runtime_error("expected rejection: " + reason);
}
}  // namespace

int main(int argc, char** argv) {
    require(argc == 2, "expected a fresh temporary directory");
    const fs::path root = argv[1];
    const auto ref = root / "continuous", other = root / "resumed", dir = other / "level-0000";
    create(ref);
    fs::copy(ref, other, fs::copy_options::recursive);
    require(digest(Json::array({"ñ/\x7f\n❤", 1e-4, 1e-5, 1.2345678901234567, 1e15, 1e16, -0.0})) ==
            "1517d89697a524ca2e99175171523da94268febacf488c2957d61b84e9801c5d", "legacy JSON encoding");
    require(compare(ref, other, pin) == inspect(ref), "exact replay");
    rejected("separate", [&] { compare(ref, ref, pin); });
    rejected("frozen", [&] { compare(ref, other, string(64,'0')); });
    fs::create_directories(root / "elsewhere/subdir");
    fs::create_directory_symlink(fs::absolute(root / "elsewhere/subdir"), root / "link");
    fs::copy(ref, root / "elsewhere/continuous", fs::copy_options::recursive);
    write(root / "elsewhere/continuous/SHEETS.json", "corrupt");
    rejected("parent traversal", [&] { compare(ref, root / "link/../continuous", pin); });
    const auto check = [&] { inspect(other); };
    const auto restore = [&] {
        fs::copy_file(ref / "level-0000/work.sqlite", dir / "work.sqlite", fs::copy_options::overwrite_existing);
    };
    write(dir / tile, "changed");
    rejected("changed product", check);
    sql(dir, "UPDATE files SET sha='" + sha(dir / tile) + "' WHERE name='" + tile + "'");
    rejected("replay changed", [&] { compare(ref, other, pin); });
    write(dir / tile, "fixture");
    restore();
    for (auto file : {"overview.png", "sheet.png", "mask.png"}) {
        sql(dir, "DELETE FROM files WHERE name='" + prefix + "/" + file + "'");
        rejected("render product", check);
        restore();
    }
    const auto manifest = other / "SHEETS.json";
    const auto sheets = read(manifest);
    write(manifest, sheets.dump() + string("\0garbage", 8));
    rejected("invalid JSON input", [&] { compare(ref, other, pin); });
    for (auto change : Json::parse(R"([{"status":"PAUSED"},{"route":"matrix"},{"level_receipts":{}},{"levels":{}}])")) {
        auto edited = sheets;
        edited.update(change);
        write(manifest, edited.dump());
        rejected("completed native bundle", check);
    }
    write(manifest, R"({"levels":{},"levels":{}})");
    rejected("duplicate JSON key", check);
    const auto original = read(dir / "LEVEL.json");
    for (auto pieces : Json::parse(R"([[],[{"faces":2,"aside_faces":1}],[{"faces":1,"aside_faces":0}]])")) {
        auto level = original, edited = sheets;
        level["sheet_flatten"]["pieces"] = pieces;
        write(dir / "LEVEL.json", level.dump());
        auto hash = sha(dir / "LEVEL.json");
        level["level_value"] = 0;
        edited["levels"]["level-0000"] = level;
        edited["level_receipts"]["level-0000"] = hash;
        write(manifest, edited.dump());
        sql(dir, "UPDATE files SET sha='" + hash + "',bytes=" +
            std::to_string(fs::file_size(dir / "LEVEL.json")) + " WHERE name='LEVEL.json'");
        rejected("incomplete sheet", check);
    }
    restore();
    write(manifest, sheets.dump());
    write(dir / "LEVEL.json", original.dump());
    auto identity = read(dir / "IDENTITY.json");
    identity["settings"]["parameterizer"]["solver"] = "flatboi-slim";
    write(dir / "IDENTITY.json", identity.dump());
    rejected("CUDA identity", check);
    fs::copy_file(ref / "level-0000/IDENTITY.json", dir / "IDENTITY.json", fs::copy_options::overwrite_existing);
    sql(dir, "INSERT INTO files VALUES ('../other','',1)");
    rejected("unsafe", check);
    restore();
    auto tif = dir / prefix / "tifxyz/x.tif";
    write(tif, "tamper");
    rejected("changed product", check);
    fs::remove(tif);
    fs::create_symlink(ref / "level-0000" / prefix / "tifxyz/x.tif", tif);
    rejected("linked product", check);
    fs::remove(tif);
    write(tif, "payload");
    std::cout << "sheet export replay: PASS\n";
}
