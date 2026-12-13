#pragma once

#include "wf/prepared.hpp"

namespace wf {
std::string read_problem(const char* path);
std::string sha256(std::string_view bytes);

// An exclusive lock covers the entire read/advance/publish transaction.
class Session {
public:
    Session(const char* path, bool create, bool read_only);
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    State load(const Problem& problem, std::string* generation = nullptr) const;
    PagedState load_paged(const Problem& problem, std::string* generation = nullptr) const;
    std::string publish(const Problem& problem, const PagedState& state) const;
    std::string publish(const Problem& problem, const State& state) const;

private:
    struct InitialDirectory;
    std::unique_ptr<InitialDirectory> initial_;
    template<class S> S load_state(const Problem& problem, std::string* generation) const;
    template<class S> std::string publish_state(const Problem& problem, const S& state) const;
    int directory_;
    bool read_only_;
};
}  // namespace wf
