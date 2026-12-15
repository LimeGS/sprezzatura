#include <sprezzatura/sdk.hpp>
#include <wf/json.hpp>
#include <wf/prepared.hpp>

extern "C" int check_abi(void);

int main(int argc, char** argv) {
    if (argc != 3 || !check_abi() || sprezzatura::identity() != argv[1]) return 1;
    const auto result = sprezzatura::run({"doctor"});
    if (!result.ok() || result.json.find(argv[1]) == std::string::npos) return 1;
    const auto catalogue = wf::flow::read_json(argv[2]);
    if (catalogue.dump() != wf::flow::parse_json(sprezzatura::catalogue()).dump()) return 1;
    const wf::PagedVector zeros(2, false);
    return zeros.size() == 2 && zeros[1] == 0.0 ? 0 : 1;
}
