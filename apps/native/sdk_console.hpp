#pragma once

#include "wf/json.hpp"

#include <optional>

namespace sdk {
using wf::flow::Json;
using Strings = std::vector<std::string>;

struct Options {
    std::string command, executable = "sprezzatura-native";
    std::optional<long> width, workers, factor;
    bool spill = false, amg = false;
    Strings paths, profiles;
    std::optional<std::string> library, checkpoint, run, order;
    bool trust = false;
    long iterations = 0;
};

int session(const Options& options, const std::string& program);
Json probe(const Options& options, const std::string& program);
Json transfer_generation(const Options& options);
} // namespace sdk
