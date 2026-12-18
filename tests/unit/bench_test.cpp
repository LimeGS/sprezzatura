#include "stages.hpp"

using namespace bench;

int main(int, char** argv) try {
    auto path = (fs::canonical(argv[0]).parent_path() / "stage-XXXXXX").string();
    require(mkdtemp(path.data()), "mkdtemp failed");
    auto log = Path(path) / "events.jsonl";
    write_new(log, R"({"event":"stage.start","stage":"prepare","elapsed_s":1.0}
{"event":"stage.end","stage":"prepare","elapsed_s":3.5}
{"event":"stage.start","stage":"field","elapsed_s":3.5}
{"event":"stage.end","stage":"field","elapsed_s":10.0}
)");
    require(stage_seconds(log) == Json{{"prepare", 2.5}, {"field", 6.5}}, "wrong stage duration");
    Shape shape{100, 100, 100};
    auto [lo, hi] = crop(shape, 50, nullptr);
    require(lo == Shape{25, 25, 25} && hi == Shape{75, 75, 75}, "wrong center crop");
    for (auto start : {"80,0,0", "-1,0,0", "1,2"}) {
        bool rejected = false;
        try { crop(shape, 50, start); } catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "invalid crop accepted");
    }
    auto fractions = band();
    require(fractions.at("source") == "measured scrolls" &&
            banded(1000, fractions).at("mean") == 243., "incorrect band");
    double last = 0;
    for (auto key : shares) {
        require(fractions.at(key) >= last && banded(10, band(.4)).at(key) == 4., "incorrect occupied share");
        last = fractions.at(key);
    }
    auto ct = Path(path) / "ct.npy";
    synthetic(ct, 9, true);
    require(digest(ct) == "e49b296e137a689c96f5a31c512a0ed94ed97718594de65e2b2b28186c1b78fb", "spiral drift");
    fs::remove_all(path);
} catch (const std::exception& e) {
    return fail(e);
}
