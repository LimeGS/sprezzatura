#pragma once

#include "wf/prepared.hpp"

namespace wf {
std::string read_problem(const char* path);
std::string sha256(std::string_view bytes);

// Hold a nonblocking directory lock for the lifetime of the session.
// Readers share the lock. A writer holds it through load, advance and publish.
// For a new session, supply an unused path and publish generation zero first.
class Session {
public:
    Session(const char* path, bool create, bool read_only);
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    // Load the generation named by CURRENT. If requested, copy its digest
    // to generation. Check the returned state with Problem::verify.
    State load(const Problem& problem, std::string* generation = nullptr) const;
    PagedState load_paged(const Problem& problem, std::string* generation = nullptr) const;
    // Return the generation digest after publication. If publication throws,
    // check CURRENT before retrying. A failed sync can follow a rename.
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
