#include "drivers.hpp"
#include <charconv>
#include <iostream>

namespace quant {
Json message() {
    std::string line;
    require(bool(std::getline(std::cin,line)), "missing JSON input");
    return Json::parse(line);
}
int option(std::string_view text) {
    int value = 0;
    const auto end = text.data()+text.size();
    auto result = std::from_chars(text.data(),end,value);
    require(result.ec == std::errc{} && result.ptr == end,"invalid rank or step count");
    return value;
}
Json evaluate(const Json& request) {
    Cube c{request.at("model"),request.at("side"),request.at("border"),
           request.value("worker",""),request.value("device","cpu")};
    Mapping a(request.at("reference").get<std::string>()), b(request.at("candidate").get<std::string>());
    auto ref = a.maps(), test = b.maps();
    const auto n = c.elements();
    require(ref.size() == test.size() && !ref.empty() && ref.size()%n == 0,"expected paired NCZYX maps");
    Json out = Json::array();
    for (size_t i = 0; i < ref.size(); i += n)
        out.push_back(geometry(c,ref.subspan(i,n),test.subspan(i,n),request.value("limits",Json::object())));
    return out;
}
} // namespace quant

int main(int argc,char** argv) try {
    using namespace quant;
    require(argc >= 2,"usage: quant-offline dataset|pipeline|replay|surface|bench|bf16|distill|search|model|defaults|evaluate|geometry|fit-policy|audit");
    const std::string command = argv[1];
    Json output;
    if (command == "dataset") { dataset(Names(argv+2,argv+argc)); return 0; }
    if (command == "pipeline" || command == "surface" || command == "replay") {
        const auto executable = fs::canonical(fs::exists("/proc/self/exe") ? "/proc/self/exe" : argv[0]);
        Names args(argv+2,argv+argc);
        if (command == "pipeline") { pipeline(args,executable); return 0; }
        if (command == "surface") { surface_study(args,executable); return 0; }
        output = replay(args,executable);
        std::cout << output << '\n';
        return output.at("passed").get<bool>() ? 0 : 2;
    }
    if (command == "bf16") {
        auto report = bf16(Names(argv+2,argv+argc));
        for (auto key : {"baseline","candidate","passed","speedup"}) output[key] = report.at(key);
        std::cout << output << '\n';
        return report.at("passed").get<bool>() ? 0 : 1;
    }
    if (command == "bench") output = bench(Names(argv+2,argv+argc));
    else if (command == "distill") {
        require(argc >= 5 && argc <= 7,"distill PROFILE TEACHER STUDENT [RANK [STEPS]]");
        output = distill(argv[2],Mapping(argv[3]).maps(),Mapping(argv[4]).maps(),
                         argc > 5 ? option(argv[5]) : 1,argc > 6 ? option(argv[6]) : 16);
    } else if (command == "geometry" && argc == 5) output = products(argv[2],argv[3],argv[4]);
    else if (command == "defaults" && argc == 3) output = defaults(argv[2]);
    else {
        require(argc == 2,"unexpected arguments");
        const auto request = message();
        if (command == "search") output = search(request,[](const Json& layers) {
            std::cout << Json{{"evaluate",layers}} << std::endl;
            return message();
        });
        else if (command == "evaluate") output = evaluate(request);
        else if (command == "model")
            output = cost_model(request.at("inventory"),request.at("layers"),request.at("reference_ms"),
                                request.at("retry"));
        else if (command == "fit-policy") output = fit_policy(request.at("rows"),request.value("allowed",0.));
        else if (command == "audit") output = audit(request.at("policy"),request.at("rows"));
        else throw std::invalid_argument("unknown offline command");
    }
    std::cout << output << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << "quant-offline: " << e.what() << '\n';
    return argc > 1 && std::string_view(argv[1]) == "replay" ? 1 : 2;
}
